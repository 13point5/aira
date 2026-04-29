import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import {
  FaceLandmarker,
  FilesetResolver,
  type NormalizedLandmark,
} from "@mediapipe/tasks-vision"
import { HugeiconsIcon } from "@hugeicons/react"
import {
  CameraAiIcon,
  CameraOff02Icon,
  CrownIcon,
  GlassesIcon,
  PlayIcon,
  SparklesIcon,
  SwitchCameraIcon,
} from "@hugeicons/core-free-icons"

import { Button } from "@/components/ui/button"

type FilterId = "mustache" | "glasses" | "crown"
type FilterAnchor = "mustache" | "glasses" | "head"
type CameraFacingMode = "user" | "environment"
type TrackerStatus = "idle" | "loading" | "ready" | "running" | "error"
type CodexAssetJobStatus = "queued" | "running" | "done" | "error" | "cancelled"

type CodexAssetJob = {
  anchor?: FilterAnchor
  error?: string
  id: string
  label?: string
  logs: string[]
  path?: string
  status: CodexAssetJobStatus
}

type FilterDefinition = {
  anchor: FilterAnchor
  asset: string
  icon: typeof SparklesIcon
  id: string
  label: string
}

type GeneratedFilterAsset = {
  anchor?: FilterAnchor
  label?: string
  path: string
}

type Point = {
  x: number
  y: number
}

type AssetPose = Point & {
  height: number
  rotation: number
  width: number
}

type RuntimeStats = {
  faces: number
  fps: number
}

const TASKS_VISION_VERSION = "0.10.35"
const WASM_ROOT = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${TASKS_VISION_VERSION}/wasm`
const FACE_LANDMARKER_MODEL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"

const FILTERS: FilterDefinition[] = [
  {
    id: "mustache",
    label: "Mustache",
    asset: "/assets/filters/mustache.svg",
    anchor: "mustache",
    icon: SparklesIcon,
  },
  {
    id: "glasses",
    label: "Glasses",
    asset: "/assets/filters/glasses.svg",
    anchor: "glasses",
    icon: GlassesIcon,
  },
  {
    id: "crown",
    label: "Crown",
    asset: "/assets/filters/crown.svg",
    anchor: "head",
    icon: CrownIcon,
  },
]

const INITIAL_FILTERS: Record<FilterId, boolean> = {
  crown: true,
  glasses: false,
  mustache: true,
}

const LANDMARKS = {
  chin: 152,
  forehead: 10,
  leftEyeOuter: 33,
  leftMouth: 61,
  leftTemple: 234,
  noseTip: 1,
  rightEyeOuter: 263,
  rightMouth: 291,
  rightTemple: 454,
  upperLip: 13,
} as const

function landmarkToPoint(
  landmark: NormalizedLandmark,
  canvas: HTMLCanvasElement
): Point {
  return {
    x: landmark.x * canvas.width,
    y: landmark.y * canvas.height,
  }
}

function midpoint(a: Point, b: Point): Point {
  return {
    x: (a.x + b.x) / 2,
    y: (a.y + b.y) / 2,
  }
}

function distance(a: Point, b: Point) {
  return Math.hypot(a.x - b.x, a.y - b.y)
}

function angle(a: Point, b: Point) {
  return Math.atan2(b.y - a.y, b.x - a.x)
}

function angleDelta(from: number, to: number) {
  return Math.atan2(Math.sin(to - from), Math.cos(to - from))
}

function smoothPose(
  previous: AssetPose | undefined,
  next: AssetPose
): AssetPose {
  if (!previous) {
    return next
  }

  const amount = 0.32

  return {
    x: previous.x + (next.x - previous.x) * amount,
    y: previous.y + (next.y - previous.y) * amount,
    width: previous.width + (next.width - previous.width) * amount,
    height: previous.height + (next.height - previous.height) * amount,
    rotation:
      previous.rotation + angleDelta(previous.rotation, next.rotation) * amount,
  }
}

function computePose(
  anchor: FilterAnchor,
  landmarks: NormalizedLandmark[],
  canvas: HTMLCanvasElement
): AssetPose | null {
  const point = (index: number) => {
    const landmark = landmarks[index]

    return landmark ? landmarkToPoint(landmark, canvas) : null
  }

  const leftMouth = point(LANDMARKS.leftMouth)
  const rightMouth = point(LANDMARKS.rightMouth)
  const leftEyeOuter = point(LANDMARKS.leftEyeOuter)
  const rightEyeOuter = point(LANDMARKS.rightEyeOuter)
  const leftTemple = point(LANDMARKS.leftTemple)
  const rightTemple = point(LANDMARKS.rightTemple)
  const forehead = point(LANDMARKS.forehead)
  const chin = point(LANDMARKS.chin)
  const upperLip = point(LANDMARKS.upperLip)
  const noseTip = point(LANDMARKS.noseTip)

  if (anchor === "mustache") {
    if (!leftMouth || !rightMouth || !upperLip || !noseTip) {
      return null
    }

    const mouthCenter = midpoint(leftMouth, rightMouth)
    const mouthWidth = distance(leftMouth, rightMouth)
    const width = mouthWidth * 1.72

    return {
      x: mouthCenter.x,
      y: (upperLip.y + noseTip.y) / 2 + width * 0.08,
      width,
      height: width * 0.44,
      rotation: angle(leftMouth, rightMouth),
    }
  }

  if (anchor === "glasses") {
    if (!leftEyeOuter || !rightEyeOuter) {
      return null
    }

    const width = distance(leftEyeOuter, rightEyeOuter) * 1.42
    const center = midpoint(leftEyeOuter, rightEyeOuter)

    return {
      x: center.x,
      y: center.y + width * 0.015,
      width,
      height: width * 0.38,
      rotation: angle(leftEyeOuter, rightEyeOuter),
    }
  }

  if (!leftTemple || !rightTemple || !forehead || !chin) {
    return null
  }

  const faceWidth = distance(leftTemple, rightTemple)
  const faceHeight = distance(forehead, chin)
  const width = faceWidth * 1.18

  return {
    x: forehead.x,
    y: forehead.y - faceHeight * 0.22,
    width,
    height: width * 0.68,
    rotation: angle(leftTemple, rightTemple),
  }
}

function drawAsset(
  context: CanvasRenderingContext2D,
  image: HTMLImageElement | undefined,
  pose: AssetPose
) {
  if (!image?.complete || image.naturalWidth === 0) {
    return
  }

  context.save()
  context.translate(pose.x, pose.y)
  context.rotate(pose.rotation)
  context.drawImage(
    image,
    -pose.width / 2,
    -pose.height / 2,
    pose.width,
    pose.height
  )
  context.restore()
}

function fitCanvasToVideo(canvas: HTMLCanvasElement, video: HTMLVideoElement) {
  const width = video.videoWidth
  const height = video.videoHeight

  if (
    width > 0 &&
    height > 0 &&
    (canvas.width !== width || canvas.height !== height)
  ) {
    canvas.width = width
    canvas.height = height
  }
}

function stopStream(stream: MediaStream | null) {
  stream?.getTracks().forEach((track) => track.stop())
}

function generatedFilterId(path: string) {
  return `generated:${path}`
}

function buildGeneratedFilter(
  asset: GeneratedFilterAsset,
  bustCache = false
): FilterDefinition {
  return {
    id: generatedFilterId(asset.path),
    label: asset.label || "Generated asset",
    asset: bustCache ? `${asset.path}?t=${Date.now()}` : asset.path,
    anchor: asset.anchor || "head",
    icon: SparklesIcon,
  }
}

function mergeGeneratedFilters(
  current: FilterDefinition[],
  generated: FilterDefinition[]
) {
  const existingIds = new Set(current.map((filter) => filter.id))
  const next = [...current]

  for (const filter of generated) {
    if (!existingIds.has(filter.id)) {
      next.push(filter)
      existingIds.add(filter.id)
    }
  }

  return next
}

function delay(ms: number) {
  return new Promise((resolve) => {
    window.setTimeout(resolve, ms)
  })
}

async function pollCodexAssetJob(
  jobId: string,
  onUpdate: (job: CodexAssetJob) => void
) {
  while (true) {
    await delay(1200)

    const response = await fetch(
      `/api/codex/generate-filter-status?id=${encodeURIComponent(jobId)}`
    )
    const result = (await response.json()) as CodexAssetJob
    onUpdate(result)

    if (!response.ok) {
      throw new Error(result.error || "Unable to read Codex job status.")
    }

    if (
      result.status === "done" ||
      result.status === "error" ||
      result.status === "cancelled"
    ) {
      return result
    }
  }
}

async function fetchGeneratedFilterAssets() {
  const response = await fetch("/api/codex/generated-filters")
  const result = (await response.json()) as {
    assets?: GeneratedFilterAsset[]
  }

  if (!response.ok || !result.assets) {
    return []
  }

  return result.assets
}

export function App() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const assetRequestIdRef = useRef(0)
  const faceLandmarkerRef = useRef<FaceLandmarker | null>(null)
  const filterImagesRef = useRef<Record<string, HTMLImageElement>>({})
  const facingModeRef = useRef<CameraFacingMode>("user")
  const frameRef = useRef<number | null>(null)
  const isMountedRef = useRef(false)
  const lastVideoTimeRef = useRef(-1)
  const latestFaceLandmarksRef = useRef<NormalizedLandmark[][]>([])
  const smoothedPosesRef = useRef<Record<string, AssetPose>>({})
  const startRequestIdRef = useRef(0)
  const statsRef = useRef({
    faces: 0,
    frameCount: 0,
    fps: 0,
    lastStatsAt: 0,
  })
  const streamRef = useRef<MediaStream | null>(null)
  const videoRef = useRef<HTMLVideoElement | null>(null)

  const [activeFilters, setActiveFilters] =
    useState<Record<string, boolean>>(INITIAL_FILTERS)
  const [assetAnchor, setAssetAnchor] = useState<FilterAnchor>("head")
  const [assetJob, setAssetJob] = useState<CodexAssetJob | null>(null)
  const [assetPrompt, setAssetPrompt] = useState("")
  const [assetRequestError, setAssetRequestError] = useState("")
  const [filters, setFilters] = useState(FILTERS)
  const [error, setError] = useState("")
  const [facingMode, setFacingMode] = useState<CameraFacingMode>("user")
  const [isGeneratingAsset, setIsGeneratingAsset] = useState(false)
  const [mirrorPreview, setMirrorPreview] = useState(true)
  const [status, setStatus] = useState<TrackerStatus>("idle")
  const [stats, setStats] = useState<RuntimeStats>({ faces: 0, fps: 0 })

  const activeFilterDefinitions = useMemo(
    () => filters.filter((filter) => activeFilters[filter.id]),
    [activeFilters, filters]
  )

  const activeFiltersRef = useRef(activeFilterDefinitions)

  useEffect(() => {
    activeFiltersRef.current = activeFilterDefinitions
  }, [activeFilterDefinitions])

  useEffect(() => {
    facingModeRef.current = facingMode
  }, [facingMode])

  useEffect(() => {
    const images = { ...filterImagesRef.current }

    for (const filter of filters) {
      if (images[filter.id]) {
        continue
      }

      const image = new Image()
      image.decoding = "async"
      image.src = filter.asset
      images[filter.id] = image
    }

    filterImagesRef.current = images
  }, [filters])

  useEffect(() => {
    let isCancelled = false

    async function loadGeneratedFilters() {
      try {
        const assets = await fetchGeneratedFilterAssets()

        if (isCancelled) {
          return
        }

        const generatedFilters = assets.map((asset) =>
          buildGeneratedFilter(asset)
        )

        setFilters((current) =>
          mergeGeneratedFilters(current, generatedFilters)
        )
        setActiveFilters((current) => {
          const next = { ...current }

          for (const filter of generatedFilters) {
            next[filter.id] = current[filter.id] ?? false
          }

          return next
        })
      } catch {
        // Generated filters are a local convenience; camera startup should not depend on this.
      }
    }

    void loadGeneratedFilters()

    return () => {
      isCancelled = true
    }
  }, [])

  const resetCameraRuntime = useCallback(() => {
    if (frameRef.current !== null) {
      cancelAnimationFrame(frameRef.current)
      frameRef.current = null
    }

    stopStream(streamRef.current)
    streamRef.current = null

    if (videoRef.current) {
      videoRef.current.srcObject = null
    }

    const canvas = canvasRef.current
    const context = canvas?.getContext("2d")
    if (canvas && context) {
      context.clearRect(0, 0, canvas.width, canvas.height)
    }

    smoothedPosesRef.current = {}
    latestFaceLandmarksRef.current = []
    lastVideoTimeRef.current = -1
    setStats({ faces: 0, fps: 0 })
  }, [])

  const stopCamera = useCallback(() => {
    startRequestIdRef.current += 1
    resetCameraRuntime()
    setStatus((current) => (current === "error" ? current : "ready"))
  }, [resetCameraRuntime])

  const loadFaceLandmarker = useCallback(async () => {
    if (faceLandmarkerRef.current) {
      return faceLandmarkerRef.current
    }

    if (isMountedRef.current) {
      setStatus("loading")
    }

    const vision = await FilesetResolver.forVisionTasks(WASM_ROOT)

    try {
      faceLandmarkerRef.current = await FaceLandmarker.createFromOptions(
        vision,
        {
          baseOptions: {
            delegate: "GPU",
            modelAssetPath: FACE_LANDMARKER_MODEL,
          },
          numFaces: 3,
          outputFaceBlendshapes: false,
          runningMode: "VIDEO",
        }
      )
    } catch {
      faceLandmarkerRef.current = await FaceLandmarker.createFromOptions(
        vision,
        {
          baseOptions: {
            delegate: "CPU",
            modelAssetPath: FACE_LANDMARKER_MODEL,
          },
          numFaces: 3,
          outputFaceBlendshapes: false,
          runningMode: "VIDEO",
        }
      )
    }

    if (isMountedRef.current) {
      setStatus("ready")
    }

    return faceLandmarkerRef.current
  }, [])

  const drawFrame = useCallback(function processFrame() {
    const canvas = canvasRef.current
    const context = canvas?.getContext("2d")
    const faceLandmarker = faceLandmarkerRef.current
    const video = videoRef.current

    if (!canvas || !context || !faceLandmarker || !video) {
      return
    }

    if (video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
      frameRef.current = requestAnimationFrame(processFrame)
      return
    }

    fitCanvasToVideo(canvas, video)

    if (lastVideoTimeRef.current !== video.currentTime) {
      lastVideoTimeRef.current = video.currentTime

      const result = faceLandmarker.detectForVideo(video, performance.now())
      const faces = result.faceLandmarks
      latestFaceLandmarksRef.current = faces

      const now = performance.now()
      const statsTracker = statsRef.current
      statsTracker.frameCount += 1

      if (now - statsTracker.lastStatsAt > 500) {
        statsTracker.faces = faces.length
        statsTracker.fps = Math.round(
          (statsTracker.frameCount * 1000) / (now - statsTracker.lastStatsAt)
        )
        statsTracker.frameCount = 0
        statsTracker.lastStatsAt = now
        setStats({ faces: statsTracker.faces, fps: statsTracker.fps })
      }
    }

    context.clearRect(0, 0, canvas.width, canvas.height)

    const currentPoseKeys = new Set<string>()

    latestFaceLandmarksRef.current.forEach((landmarks, faceIndex) => {
      for (const filter of activeFiltersRef.current) {
        const pose = computePose(filter.anchor, landmarks, canvas)

        if (!pose) {
          continue
        }

        const poseKey = `${faceIndex}:${filter.id}`
        currentPoseKeys.add(poseKey)
        const smoothedPose = smoothPose(smoothedPosesRef.current[poseKey], pose)
        smoothedPosesRef.current[poseKey] = smoothedPose
        drawAsset(context, filterImagesRef.current[filter.id], smoothedPose)
      }
    })

    for (const poseKey of Object.keys(smoothedPosesRef.current)) {
      if (!currentPoseKeys.has(poseKey)) {
        delete smoothedPosesRef.current[poseKey]
      }
    }

    frameRef.current = requestAnimationFrame(processFrame)
  }, [])

  const startCamera = useCallback(
    async (mode = facingModeRef.current) => {
      const requestId = startRequestIdRef.current + 1
      startRequestIdRef.current = requestId

      try {
        setError("")
        setStatus("loading")
        resetCameraRuntime()

        const faceLandmarker = await loadFaceLandmarker()
        const video = videoRef.current

        if (!isMountedRef.current || startRequestIdRef.current !== requestId) {
          return
        }

        if (!video || !faceLandmarker) {
          throw new Error("Camera view is not ready yet.")
        }

        const stream = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: {
            facingMode: mode,
            height: { ideal: 720 },
            width: { ideal: 1280 },
          },
        })

        if (!isMountedRef.current || startRequestIdRef.current !== requestId) {
          stopStream(stream)
          return
        }

        streamRef.current = stream
        video.srcObject = stream
        await video.play()

        if (!isMountedRef.current || startRequestIdRef.current !== requestId) {
          stopStream(stream)
          if (streamRef.current === stream) {
            streamRef.current = null
          }
          return
        }

        lastVideoTimeRef.current = -1
        latestFaceLandmarksRef.current = []
        statsRef.current = {
          faces: 0,
          frameCount: 0,
          fps: 0,
          lastStatsAt: performance.now(),
        }

        setFacingMode(mode)
        setStatus("running")
        frameRef.current = requestAnimationFrame(drawFrame)
      } catch (caughtError) {
        if (!isMountedRef.current || startRequestIdRef.current !== requestId) {
          return
        }

        stopStream(streamRef.current)
        streamRef.current = null
        setStatus("error")
        setError(
          caughtError instanceof Error
            ? caughtError.message
            : "Unable to start the camera."
        )
      }
    },
    [drawFrame, loadFaceLandmarker, resetCameraRuntime]
  )

  useEffect(() => {
    isMountedRef.current = true
    void startCamera()

    return () => {
      isMountedRef.current = false
      startRequestIdRef.current += 1
      resetCameraRuntime()

      const faceLandmarker = faceLandmarkerRef.current
      faceLandmarkerRef.current = null
      void faceLandmarker?.close()
    }
  }, [resetCameraRuntime, startCamera])

  const toggleFilter = (filterId: string) => {
    setActiveFilters((current) => ({
      ...current,
      [filterId]: !current[filterId],
    }))
  }

  const generateAsset = async () => {
    const prompt = assetPrompt.trim()

    if (!prompt || isGeneratingAsset) {
      return
    }

    const requestId = assetRequestIdRef.current + 1
    assetRequestIdRef.current = requestId
    setAssetRequestError("")
    setAssetJob(null)
    setIsGeneratingAsset(true)

    try {
      const response = await fetch("/api/codex/generate-filter", {
        body: JSON.stringify({ anchor: assetAnchor, prompt }),
        headers: {
          "content-type": "application/json",
        },
        method: "POST",
      })
      const result = (await response.json()) as {
        anchor?: FilterAnchor
        error?: string
        id?: string
        label?: string
        logs?: string[]
        path?: string
        status?: CodexAssetJobStatus
      }

      if (!response.ok || !result.id) {
        throw new Error(result.error || "Codex did not start an asset job.")
      }

      const startedJob: CodexAssetJob = {
        id: result.id,
        anchor: result.anchor,
        error: result.error,
        label: result.label,
        logs: result.logs || [],
        path: result.path,
        status: result.status || "queued",
      }
      setAssetJob(startedJob)

      const completedJob = await pollCodexAssetJob(result.id, (job) => {
        if (assetRequestIdRef.current === requestId) {
          setAssetJob(job)
        }
      })

      if (assetRequestIdRef.current !== requestId) {
        return
      }

      if (completedJob.status !== "done" || !completedJob.path) {
        throw new Error(completedJob.error || "Codex did not return an asset.")
      }

      const generatedFilter = buildGeneratedFilter(
        {
          anchor: completedJob.anchor || assetAnchor,
          label: completedJob.label || prompt,
          path: completedJob.path,
        },
        true
      )

      setFilters((current) => mergeGeneratedFilters(current, [generatedFilter]))
      setActiveFilters((current) => ({
        ...current,
        [generatedFilter.id]: true,
      }))
      setAssetPrompt("")
    } catch (caughtError) {
      if (assetRequestIdRef.current !== requestId) {
        return
      }

      setAssetRequestError(
        caughtError instanceof Error
          ? caughtError.message
          : "Unable to generate asset with local Codex."
      )
    } finally {
      if (assetRequestIdRef.current === requestId) {
        setIsGeneratingAsset(false)
      }
    }
  }

  const cancelAssetGeneration = async () => {
    const jobId = assetJob?.id
    assetRequestIdRef.current += 1
    setIsGeneratingAsset(false)

    if (!jobId) {
      return
    }

    try {
      const response = await fetch(
        `/api/codex/generate-filter-cancel?id=${encodeURIComponent(jobId)}`,
        { method: "POST" }
      )
      const result = (await response.json()) as CodexAssetJob

      if (response.ok) {
        setAssetJob(result)
      }
    } catch {
      setAssetRequestError("Unable to cancel Codex image generation.")
    }
  }

  const switchCamera = () => {
    const nextMode = facingModeRef.current === "user" ? "environment" : "user"
    setFacingMode(nextMode)

    if (status === "running") {
      void startCamera(nextMode)
    }
  }

  const isRunning = status === "running"
  const isBusy = status === "loading"
  const previewTransform = mirrorPreview ? "scaleX(-1)" : undefined

  return (
    <main className="min-h-svh bg-background text-foreground">
      <div className="mx-auto grid min-h-svh max-w-7xl gap-4 p-4 lg:grid-cols-[minmax(0,1fr)_22rem]">
        <section className="flex min-h-0 flex-col gap-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h1 className="text-xl font-semibold tracking-normal">Aira</h1>
              <div className="mt-1 flex flex-wrap gap-2 text-xs text-muted-foreground">
                <span>{status}</span>
                <span>{stats.faces} faces</span>
                <span>{stats.fps} fps</span>
              </div>
            </div>

            <div className="flex flex-wrap gap-2">
              <Button
                disabled={isBusy}
                onClick={() => (isRunning ? stopCamera() : void startCamera())}
                size="lg"
              >
                <HugeiconsIcon
                  aria-hidden="true"
                  icon={isRunning ? CameraOff02Icon : PlayIcon}
                  size={16}
                />
                {isRunning ? "Stop" : "Start"}
              </Button>
              <Button
                disabled={isBusy}
                onClick={switchCamera}
                size="lg"
                variant="outline"
              >
                <HugeiconsIcon
                  aria-hidden="true"
                  icon={SwitchCameraIcon}
                  size={16}
                />
                Switch
              </Button>
            </div>
          </div>

          <div className="relative grid min-h-[28rem] flex-1 place-items-center overflow-hidden rounded-lg border bg-zinc-950">
            <video
              ref={videoRef}
              aria-label="Camera preview"
              className="absolute inset-0 h-full w-full object-contain"
              muted
              playsInline
              style={{ transform: previewTransform }}
            />
            <canvas
              ref={canvasRef}
              aria-label="Face landmark and filter overlay"
              className="absolute inset-0 h-full w-full object-contain"
              style={{ transform: previewTransform }}
            />

            {!isRunning && (
              <div className="relative z-10 flex max-w-sm flex-col items-center gap-3 px-6 text-center text-white">
                <div className="grid size-12 place-items-center rounded-lg border border-white/20 bg-white/10">
                  <HugeiconsIcon
                    aria-hidden="true"
                    icon={CameraAiIcon}
                    size={24}
                  />
                </div>
                <Button
                  disabled={isBusy}
                  onClick={() => void startCamera()}
                  size="lg"
                >
                  <HugeiconsIcon aria-hidden="true" icon={PlayIcon} size={16} />
                  Start camera
                </Button>
                {error && <p className="text-sm text-red-200">{error}</p>}
              </div>
            )}
          </div>
        </section>

        <aside className="flex min-h-0 flex-col gap-4 rounded-lg border bg-card p-4 text-card-foreground">
          <div>
            <h2 className="text-sm font-medium">Filters</h2>
            <div className="mt-3 grid gap-2">
              {filters.map((filter) => {
                const isActive = activeFilters[filter.id]

                return (
                  <Button
                    aria-pressed={isActive}
                    className="justify-start"
                    key={filter.id}
                    onClick={() => toggleFilter(filter.id)}
                    variant={isActive ? "default" : "outline"}
                  >
                    <HugeiconsIcon
                      aria-hidden="true"
                      icon={filter.icon}
                      size={16}
                    />
                    {filter.label}
                  </Button>
                )
              })}
            </div>
          </div>

          <div className="grid gap-3 border-t pt-4">
            <h2 className="text-sm font-medium">Codex asset</h2>
            <textarea
              className="min-h-20 resize-none rounded-lg border bg-background px-3 py-2 text-sm outline-none focus-visible:ring-3 focus-visible:ring-ring/50"
              disabled={isGeneratingAsset}
              maxLength={600}
              onChange={(event) => setAssetPrompt(event.target.value)}
              placeholder="wizard hat, silver tiara, neon antennae"
              value={assetPrompt}
            />
            <select
              className="h-9 rounded-lg border bg-background px-3 text-sm outline-none focus-visible:ring-3 focus-visible:ring-ring/50"
              disabled={isGeneratingAsset}
              onChange={(event) =>
                setAssetAnchor(event.target.value as FilterAnchor)
              }
              value={assetAnchor}
            >
              <option value="head">Head</option>
              <option value="glasses">Eyes</option>
              <option value="mustache">Mouth</option>
            </select>
            <div className="grid grid-cols-[1fr_auto] gap-2">
              <Button
                disabled={isGeneratingAsset || assetPrompt.trim().length < 3}
                onClick={() => void generateAsset()}
              >
                <HugeiconsIcon
                  aria-hidden="true"
                  icon={SparklesIcon}
                  size={16}
                />
                {isGeneratingAsset
                  ? `Generating ${assetJob?.status || ""}`.trim()
                  : "Generate"}
              </Button>
              {isGeneratingAsset && (
                <Button
                  onClick={() => void cancelAssetGeneration()}
                  variant="outline"
                >
                  Cancel
                </Button>
              )}
            </div>
            {assetJob && (
              <div className="grid gap-2 rounded-lg border bg-muted/30 p-3 text-xs">
                <div className="flex items-center justify-between gap-3">
                  <span className="font-medium capitalize">
                    {assetJob.status}
                  </span>
                  <span className="text-muted-foreground">
                    {assetJob.id.slice(0, 8)}
                  </span>
                </div>
                {assetJob.logs.length > 0 ? (
                  <pre className="max-h-32 overflow-auto font-mono text-[11px] leading-relaxed break-words whitespace-pre-wrap text-muted-foreground">
                    {assetJob.logs.slice(-8).join("\n")}
                  </pre>
                ) : (
                  <p className="text-muted-foreground">
                    Queued local Codex process.
                  </p>
                )}
              </div>
            )}
            {assetRequestError && (
              <p className="text-xs text-destructive">{assetRequestError}</p>
            )}
          </div>

          <div className="grid gap-3 border-t pt-4">
            <label className="flex items-center justify-between gap-3 text-sm">
              <span className="inline-flex items-center gap-2">
                <HugeiconsIcon
                  aria-hidden="true"
                  icon={SwitchCameraIcon}
                  size={16}
                />
                Mirror
              </span>
              <input
                checked={mirrorPreview}
                className="size-4 accent-primary"
                onChange={(event) => setMirrorPreview(event.target.checked)}
                type="checkbox"
              />
            </label>
          </div>

          <div className="grid gap-2 border-t pt-4 text-xs text-muted-foreground">
            <div className="flex justify-between gap-3">
              <span>Facing</span>
              <span>{facingMode}</span>
            </div>
            <div className="flex justify-between gap-3">
              <span>Model</span>
              <span>MediaPipe FaceLandmarker</span>
            </div>
            <div className="flex justify-between gap-3">
              <span>Assets</span>
              <span>static SVG</span>
            </div>
          </div>
        </aside>
      </div>
    </main>
  )
}

export default App
