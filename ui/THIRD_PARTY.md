# Third-party software and design-source review

No external UI component source was copied into this project. Components and styles in `src/` are hand-written for AutoWSP.

Runtime npm dependencies are installed through `package-lock.json` and carry their own licenses. The major direct dependencies are:

- React — MIT
- Vite / Vitest — MIT
- TypeScript — Apache-2.0
- three.js — MIT
- @react-three/fiber — MIT
- @react-three/postprocessing — MIT
- three-stdlib — MIT
- uPlot — MIT

Design research reviewed but **not copied**:

- React Bits — MIT plus Commons Clause; not copied because the additional restriction is a poor fit for redistributing components in an MIT-licensed public repository.
- Aceternity UI — its license restricts redistributing component/source assets; not copied.
- shadcn/ui — MIT; used only as high-level design inspiration, with no source copied.
- Magic UI — MIT; used only as high-level design inspiration, with no source copied.

The bundled v18 JSON is generated from this repository's own `docs/results/v18` evidence using `autowsp.results`. The replay event log and task-pack example are authored fixtures for this repository and are clearly labelled as demonstration data.
