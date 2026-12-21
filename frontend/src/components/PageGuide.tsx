import { useState } from "react";
import { BookOpen, ChevronDown, ChevronRight, FolderCode } from "lucide-react";
import type { CodeLocation } from "../content/projectInfo";

interface PageGuideProps {
  /** One or two sentences: what this page is for. */
  summary: string;
  /** Short steps or points: how to read or use the page. */
  points?: string[];
  /** Where the parts of this page live in the code. */
  code?: CodeLocation[];
}

/**
 * "What is this page?" box shown at the top of every page.
 * Explains the page in plain words and lists the files behind it.
 */
export function PageGuide({ summary, points = [], code = [] }: PageGuideProps) {
  const [showCode, setShowCode] = useState(false);

  return (
    <section className="card page-guide" aria-label="What is this page">
      <p className="page-guide-title">
        <BookOpen size={16} aria-hidden="true" />
        <span>What is this page?</span>
      </p>
      <p className="page-guide-summary">{summary}</p>
      {points.length > 0 && (
        <ul className="page-guide-points">
          {points.map((p) => (
            <li key={p}>{p}</li>
          ))}
        </ul>
      )}
      {code.length > 0 && (
        <div>
          <button
            type="button"
            className="page-guide-toggle"
            aria-expanded={showCode}
            onClick={() => setShowCode((v) => !v)}
          >
            {showCode ? <ChevronDown size={14} aria-hidden="true" /> : <ChevronRight size={14} aria-hidden="true" />}
            <FolderCode size={14} aria-hidden="true" />
            <span>Where is this in the code?</span>
          </button>
          {showCode && (
            <table className="page-guide-code">
              <tbody>
                {code.map((c) => (
                  <tr key={c.what + c.file}>
                    <td>{c.what}</td>
                    <td className="mono">{c.file}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      )}
    </section>
  );
}
