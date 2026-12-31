/**
 * PURPOSE: The start of the website. It puts the App into the page index.html.
 * HOW:     The two CSS files are loaded here once: first colours and sizes (tokens), then the layout.
 */
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./styles/tokens.css";
import "./styles/dashboard.css";
import { App } from "./App";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>
);
