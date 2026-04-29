import path from "path"
import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process"
import { randomUUID } from "node:crypto"
import { mkdir, readFile, readdir, stat, writeFile } from "node:fs/promises"
import { fileURLToPath } from "node:url"
import tailwindcss from "@tailwindcss/vite"
import react from "@vitejs/plugin-react"
import { defineConfig, type Plugin } from "vite"

const __dirname = path.dirname(fileURLToPath(import.meta.url))

const projectRoot = __dirname
const generatedAssetDir = path.join(
  projectRoot,
  "public",
  "assets",
  "generated"
)
const localPythonBin = path.join(projectRoot, ".venv", "bin")
const localPythonEnv = path.join(projectRoot, ".venv")
const codexJobTimeoutMs = 6 * 60 * 1000
const codexExitGraceMs = 60 * 1000
const maxCodexJobAgeMs = 30 * 60 * 1000
const maxCodexJobLogs = 120
const outputPollMs = 1000

type FilterAnchor = "mustache" | "glasses" | "head"
type CodexJobStatus = "queued" | "running" | "done" | "error" | "cancelled"

type CodexJob = {
  absoluteOutputPath: string
  anchor: FilterAnchor
  child?: ChildProcessWithoutNullStreams
  error?: string
  finishedAt?: number
  id: string
  label: string
  lastMessagePath: string
  logs: string[]
  outputWatcher?: ReturnType<typeof setInterval>
  prompt: string
  publicUrl: string
  startedAt: number
  status: CodexJobStatus
}

type GeneratedAssetMetadata = {
  anchor?: FilterAnchor
  createdAt?: number
  label?: string
  path?: string
  prompt?: string
}

const codexJobs = new Map<string, CodexJob>()

function codexImagegenPlugin(): Plugin {
  return {
    name: "aira-local-codex-imagegen",
    configureServer(server) {
      server.middlewares.use(
        "/api/codex/generate-filter",
        async (request, response) => {
          if (request.method !== "POST") {
            response.statusCode = 405
            response.setHeader("content-type", "application/json")
            response.end(JSON.stringify({ error: "Method not allowed" }))
            return
          }

          try {
            const body = await readJsonBody(request)
            const prompt =
              typeof body.prompt === "string" ? body.prompt.trim() : ""
            const anchor =
              body.anchor === "mustache" ||
              body.anchor === "glasses" ||
              body.anchor === "head"
                ? body.anchor
                : "head"

            if (prompt.length < 3) {
              sendJson(response, 400, { error: "Prompt is required." })
              return
            }

            if (prompt.length > 600) {
              sendJson(response, 400, {
                error: "Prompt must be 600 characters or fewer.",
              })
              return
            }

            await mkdir(generatedAssetDir, { recursive: true })

            const slug = slugify(prompt)
            const filename = `${slug}-${Date.now()}.png`
            const absoluteOutputPath = path.join(generatedAssetDir, filename)
            const lastMessagePath = path.join(
              generatedAssetDir,
              `${filename}.codex.txt`
            )
            const publicUrl = `/assets/generated/${filename}`

            cleanupCodexJobs()

            const job: CodexJob = {
              absoluteOutputPath,
              anchor,
              id: randomUUID(),
              label: labelFromPrompt(prompt),
              lastMessagePath,
              logs: [],
              prompt,
              publicUrl,
              startedAt: Date.now(),
              status: "queued",
            }

            codexJobs.set(job.id, job)
            runCodexJob(job)

            sendJson(response, 202, serializeCodexJob(job))
          } catch (error) {
            sendJson(response, 500, {
              error:
                error instanceof Error
                  ? error.message
                  : "Unable to generate asset with local Codex.",
            })
          }
        }
      )

      server.middlewares.use(
        "/api/codex/generate-filter-status",
        (request, response) => {
          if (request.method !== "GET") {
            sendJson(response, 405, { error: "Method not allowed" })
            return
          }

          cleanupCodexJobs()

          const url = new URL(request.url ?? "", "http://localhost")
          const jobId = url.searchParams.get("id")
          const job = jobId ? codexJobs.get(jobId) : undefined

          if (!job) {
            sendJson(response, 404, { error: "Codex job was not found." })
            return
          }

          sendJson(response, 200, serializeCodexJob(job))
        }
      )

      server.middlewares.use(
        "/api/codex/generated-filters",
        async (request, response) => {
          if (request.method !== "GET") {
            sendJson(response, 405, { error: "Method not allowed" })
            return
          }

          try {
            sendJson(response, 200, {
              assets: await listGeneratedAssets(),
            })
          } catch (error) {
            sendJson(response, 500, {
              error:
                error instanceof Error
                  ? error.message
                  : "Unable to list generated filters.",
            })
          }
        }
      )

      server.middlewares.use(
        "/api/codex/generate-filter-cancel",
        (request, response) => {
          if (request.method !== "POST") {
            sendJson(response, 405, { error: "Method not allowed" })
            return
          }

          const url = new URL(request.url ?? "", "http://localhost")
          const jobId = url.searchParams.get("id")
          const job = jobId ? codexJobs.get(jobId) : undefined

          if (!job) {
            sendJson(response, 404, { error: "Codex job was not found." })
            return
          }

          if (!isFinished(job.status)) {
            job.status = "cancelled"
            job.finishedAt = Date.now()
            job.error = "Codex image generation was cancelled."
            job.child?.kill("SIGTERM")
            appendCodexLog(job, "Cancelled local Codex process.")
          }

          sendJson(response, 200, serializeCodexJob(job))
        }
      )
    },
  }
}

async function readJsonBody(request: NodeJS.ReadableStream) {
  const chunks: Buffer[] = []

  for await (const chunk of request) {
    chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk))
  }

  if (chunks.length === 0) {
    return {}
  }

  return JSON.parse(Buffer.concat(chunks).toString("utf8")) as {
    anchor?: unknown
    prompt?: unknown
  }
}

function sendJson(
  response: {
    end: (body: string) => void
    setHeader: (name: string, value: string) => void
    statusCode: number
  },
  statusCode: number,
  data: unknown
) {
  response.statusCode = statusCode
  response.setHeader("content-type", "application/json")
  response.end(JSON.stringify(data))
}

function slugify(value: string) {
  const slug = value
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 48)

  return slug || "filter"
}

function labelFromPrompt(value: string) {
  return value.replace(/\s+/g, " ").trim().slice(0, 36)
}

function labelFromFilename(filename: string) {
  return filename
    .replace(/\.png$/i, "")
    .replace(/-\d+$/, "")
    .replace(/--+$/, "")
    .replace(/-/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, 36)
}

function inferAnchorFromLabel(label: string): FilterAnchor {
  const normalized = label.toLowerCase()

  if (
    normalized.includes("beard") ||
    normalized.includes("mustache") ||
    normalized.includes("moustache")
  ) {
    return "mustache"
  }

  if (
    normalized.includes("glasses") ||
    normalized.includes("sunglasses") ||
    normalized.includes("goggles")
  ) {
    return "glasses"
  }

  return "head"
}

async function listGeneratedAssets() {
  await mkdir(generatedAssetDir, { recursive: true })

  const entries = await readdir(generatedAssetDir, { withFileTypes: true })
  const assets = await Promise.all(
    entries
      .filter((entry) => entry.isFile() && entry.name.endsWith(".png"))
      .map(async (entry) => {
        const absolutePath = path.join(generatedAssetDir, entry.name)
        const publicUrl = `/assets/generated/${entry.name}`
        const metadata = await readGeneratedAssetMetadata(absolutePath)
        const file = await stat(absolutePath)
        const label = metadata.label || labelFromFilename(entry.name)
        const anchor =
          metadata.anchor === "mustache" ||
          metadata.anchor === "glasses" ||
          metadata.anchor === "head"
            ? metadata.anchor
            : inferAnchorFromLabel(label)

        return {
          anchor,
          createdAt: metadata.createdAt || file.mtimeMs,
          label,
          path: metadata.path || publicUrl,
        }
      })
  )

  return assets.sort((a, b) => b.createdAt - a.createdAt)
}

async function readGeneratedAssetMetadata(absolutePath: string) {
  try {
    return JSON.parse(
      await readFile(metadataPathForAsset(absolutePath), "utf8")
    ) as GeneratedAssetMetadata
  } catch {
    return {}
  }
}

function metadataPathForAsset(absolutePath: string) {
  return `${absolutePath}.meta.json`
}

function persistGeneratedAsset(job: CodexJob) {
  const metadata: GeneratedAssetMetadata = {
    anchor: job.anchor,
    createdAt: Date.now(),
    label: job.label,
    path: job.publicUrl,
    prompt: job.prompt,
  }

  void writeFile(
    metadataPathForAsset(job.absoluteOutputPath),
    `${JSON.stringify(metadata, null, 2)}\n`,
    "utf8"
  )
}

function runCodexJob(job: CodexJob) {
  job.status = "running"
  appendCodexLog(job, "Starting local Codex image generation.")

  const child = spawn(
    "codex",
    [
      "--ask-for-approval",
      "never",
      "exec",
      "--json",
      "--color",
      "never",
      "--output-last-message",
      job.lastMessagePath,
      "-C",
      projectRoot,
      "--sandbox",
      "workspace-write",
      "--skip-git-repo-check",
      buildCodexPrompt(job),
    ],
    {
      cwd: projectRoot,
      env: {
        ...process.env,
        PATH: `${localPythonBin}${path.delimiter}${process.env.PATH ?? ""}`,
        VIRTUAL_ENV: localPythonEnv,
      },
    }
  )

  let timedOut = false
  job.child = child
  child.stdin.end()
  appendCodexLog(
    job,
    "Spawned: codex --ask-for-approval never exec --json --color never --output-last-message <file> <prompt>; closed stdin"
  )

  const timeout = setTimeout(() => {
    clearInterval(outputWatcher)
    timedOut = true
    appendCodexLog(job, "Timed out waiting for Codex to save the PNG.")
    child.kill("SIGTERM")
  }, codexJobTimeoutMs)
  let lastOutputSize = -1
  const outputWatcher = setInterval(() => {
    void (async () => {
      if (isFinished(job.status)) {
        clearInterval(outputWatcher)
        return
      }

      try {
        const file = await stat(job.absoluteOutputPath)

        if (file.size <= 0) {
          return
        }

        if (file.size !== lastOutputSize) {
          lastOutputSize = file.size
          return
        }

        appendCodexLog(job, `Detected completed PNG on disk: ${job.publicUrl}`)
        clearInterval(outputWatcher)
        clearTimeout(timeout)

        const runningChild = job.child
        finishCodexJob(job, "done")

        setTimeout(() => {
          if (runningChild?.exitCode === null && !runningChild.killed) {
            appendCodexLog(
              job,
              "Codex did not exit after the PNG was ready; stopping the completed process."
            )
            runningChild.kill("SIGTERM")
          }
        }, codexExitGraceMs)
      } catch {
        // The file is not present yet.
      }
    })()
  }, outputPollMs)
  job.outputWatcher = outputWatcher

  child.stdout.on("data", (chunk) => {
    appendCodexChunk(job, "stdout", chunk)
  })

  child.stderr.on("data", (chunk) => {
    appendCodexChunk(job, "stderr", chunk)
  })

  child.on("error", (error) => {
    clearTimeout(timeout)
    clearInterval(outputWatcher)
    finishCodexJob(job, "error", error.message)
  })

  child.on("close", (code) => {
    clearTimeout(timeout)
    clearInterval(outputWatcher)
    job.child = undefined

    if (isFinished(job.status)) {
      if (job.status === "done") {
        appendCodexLog(job, `Codex process exited with code ${code}.`)
      }
      return
    }

    if (timedOut) {
      finishCodexJob(
        job,
        "error",
        "Codex image generation timed out after 6 minutes."
      )
      return
    }

    if (code !== 0) {
      finishCodexJob(job, "error", `Codex exited with code ${code}.`)
      return
    }

    void markCodexJobComplete(job)
  })
}

function buildCodexPrompt(job: CodexJob) {
  return [
    "Use the imagegen skill to generate one local camera-filter overlay asset for this project.",
    `User request: ${job.prompt}`,
    `Anchor target in Aira: ${job.anchor}`,
    `Save the final transparent PNG exactly at: ${job.absoluteOutputPath}`,
    `A local Python with Pillow is available first on PATH at: ${path.join(localPythonBin, "python3")}`,
    "The asset should be a clean overlay suitable for attaching to a person's head or face in a live camera filter.",
    "Use a transparent background. If the built-in imagegen workflow uses chroma-key removal, run that cleanup and save the final alpha PNG at the requested path.",
    "Do not edit app source code, do not update git, and do not create extra variants.",
    "Keep the final response short and include only the saved path.",
  ].join("\n")
}

async function markCodexJobComplete(job: CodexJob) {
  await appendLastCodexMessage(job)

  try {
    await stat(job.absoluteOutputPath)
    finishCodexJob(job, "done")
  } catch {
    finishCodexJob(
      job,
      "error",
      "Codex finished, but the generated asset was not found."
    )
  }
}

async function appendLastCodexMessage(job: CodexJob) {
  try {
    const message = (await readFile(job.lastMessagePath, "utf8")).trim()

    if (message) {
      appendCodexLog(job, `final: ${message}`)
    }
  } catch {
    // The JSONL event stream is still the source of truth if Codex does not write this file.
  }
}

function finishCodexJob(
  job: CodexJob,
  status: Exclude<CodexJobStatus, "queued" | "running">,
  error?: string
) {
  if (isFinished(job.status)) {
    return
  }

  job.status = status
  job.finishedAt = Date.now()
  job.error = error
  job.child = undefined
  clearInterval(job.outputWatcher)
  job.outputWatcher = undefined

  if (status === "done") {
    persistGeneratedAsset(job)
  }

  if (error) {
    appendCodexLog(job, error)
  }
}

function appendCodexChunk(
  job: CodexJob,
  source: "stdout" | "stderr",
  chunk: unknown
) {
  const lines = String(chunk)
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean)

  for (const line of lines) {
    appendCodexLog(job, `${source}: ${summarizeCodexLine(line)}`)
  }
}

function appendCodexLog(job: CodexJob, message: string) {
  job.logs.push(message.slice(0, 700))

  if (job.logs.length > maxCodexJobLogs) {
    job.logs.splice(0, job.logs.length - maxCodexJobLogs)
  }
}

function summarizeCodexLine(line: string) {
  try {
    const event = JSON.parse(line) as {
      error?: string
      item?: {
        arguments?: string
        command?: string
        name?: string
        text?: string
        type?: string
      }
      message?: string
      msg?: string
      thread_id?: string
      type?: string
    }
    const eventMessage = event.message || event.msg || event.error

    if (event.type === "thread.started" && event.thread_id) {
      return `thread.started: ${event.thread_id}`
    }

    if (event.item) {
      const itemLabel = [event.type, event.item.type].filter(Boolean).join(": ")
      const itemText =
        event.item.text ||
        event.item.command ||
        event.item.name ||
        event.item.arguments

      return itemText ? `${itemLabel}: ${itemText}` : itemLabel || line
    }

    if (eventMessage && event.type) {
      return `${event.type}: ${eventMessage}`
    }

    return event.type || eventMessage || line
  } catch {
    return line
  }
}

function isFinished(status: CodexJobStatus) {
  return status === "done" || status === "error" || status === "cancelled"
}

function cleanupCodexJobs() {
  const expiresBefore = Date.now() - maxCodexJobAgeMs

  for (const [jobId, job] of codexJobs) {
    if (job.startedAt < expiresBefore && isFinished(job.status)) {
      codexJobs.delete(jobId)
    }
  }
}

function serializeCodexJob(job: CodexJob) {
  return {
    anchor: job.anchor,
    error: job.error,
    finishedAt: job.finishedAt,
    id: job.id,
    label: job.label,
    logs: job.logs,
    path: job.status === "done" ? job.publicUrl : undefined,
    startedAt: job.startedAt,
    status: job.status,
  }
}

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), tailwindcss(), codexImagegenPlugin()],
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "./src"),
    },
  },
})
