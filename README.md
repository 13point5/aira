# Aira

Browser prototype for static camera filters attached to MediaPipe face landmarks.

## Run

```bash
pnpm install
pnpm dev
```

Open the local Vite URL. The camera starts automatically when browser camera permission is available.

## Current Prototype

- Webcam preview via `navigator.mediaDevices.getUserMedia`
- MediaPipe `FaceLandmarker` running in video mode
- Canvas overlay for static filter assets
- Static mustache, glasses, and crown SVG assets in `public/assets/filters`
- Basic pose smoothing for less jitter
- Multi-face detection enabled with `numFaces: 3`

## Checks

```bash
pnpm typecheck
pnpm lint
pnpm build
npx -y react-doctor@latest . --verbose --diff
```
