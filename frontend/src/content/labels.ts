/**
 * Some saved result files still carry old internal step names such as "(Phase 4 IID)".
 * This turns them into plain labels for the screen.
 */
export function plainLabel(text: string | null | undefined): string {
  if (!text) return "";
  return text
    .replace(/FedSoftVoting/g, "one-round voting")
    .replace(/Soft-Voting/g, "one-round voting")
    .replace(/,?\s*server_round\s*=\s*1/g, "")
    .replace(/Phase\s*\d+\s*/g, "")
    .replace(/\(\s*,\s*/g, "(")
    .replace(/\s*,\s*\)/g, ")")
    .replace(/\(\s*\)/g, "")
    .replace(/\s{2,}/g, " ")
    .trim();
}
