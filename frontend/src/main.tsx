/**
 * PURPOSE: The start of the website. It puts the App into the page index.html.
 * HOW:     The CSS files are loaded here once: colours and sizes (tokens), the layout, then the pictures.
 */
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./styles/tokens.css";
import "./styles/dashboard.css";
import "./styles/graphics.css";
import { App } from "./App";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>
);
