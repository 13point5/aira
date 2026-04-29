# Aira

Browser prototype for static camera filters attached to MediaPipe face landmarks.

## Run

```bash
pnpm install
pnpm dev
```

Open the local Vite URL. The camera starts automatically when browser camera permission is available.

For local Codex asset generation, install Codex CLI and sign in with ChatGPT:

```bash
codex login
```

The dev server exposes local-only Codex routes under `/api/codex/*`. The UI starts a background Codex job, polls its status, and loads the PNG from `public/assets/generated` after Codex saves it. Generated PNGs stay on disk and are restored into the filter list on refresh.

## Current Prototype

- Webcam preview via `navigator.mediaDevices.getUserMedia`
- MediaPipe `FaceLandmarker` running in video mode
- Canvas overlay for static filter assets
- Static mustache, glasses, and crown SVG assets in `public/assets/filters`
- Local-only Codex imagegen endpoint for generating filter assets into `public/assets/generated`
- Basic pose smoothing for less jitter
- Multi-face detection enabled with `numFaces: 3`

## Checks

```bash
pnpm typecheck
pnpm lint
pnpm build
npx -y react-doctor@latest . --verbose --diff
```
