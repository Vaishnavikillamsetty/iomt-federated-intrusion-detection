/**
 * PURPOSE: Cleans the page after every test, so tests do not change each other.
 */
import { cleanup } from "@testing-library/react";
import { afterEach } from "vitest";

afterEach(() => {
  cleanup();
});
