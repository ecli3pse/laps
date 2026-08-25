# CreditWise — run locally

1. Open this folder in VS Code
2. Open a terminal (Terminal > New Terminal) and run:

   npm install
   npm run dev

3. It'll print a local URL like http://localhost:5173 — open that in your browser (not Live Server).

That's it. Don't open App.jsx directly or use Live Server on it — JSX needs to be built by Vite first, which `npm run dev` does automatically.
