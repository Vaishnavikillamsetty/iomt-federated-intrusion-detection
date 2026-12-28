/**
 * PURPOSE: Names of the five kinds of model.
 * WHY:     Every dataset has all five kinds for two questions: is it an attack, and which type is it?
 *          That makes 3 x 5 x 2 = 30 models.
 */
export const MODEL_KINDS = {
  fedlgbm_secagg_dp: {
    name: "Our model, with privacy noise (main)",
    purpose: "The model of this project. Overview and Replay use it.",
  },
  fedlgbm_secagg: {
    name: "Our model, without privacy noise",
    purpose: "Shows what the privacy noise costs.",
  },
  centralized_baseline: {
    name: "All data on one computer (comparison)",
    purpose: "Shows what is possible when data is shared.",
  },
  federated_iid: {
    name: "Older federated version, equal gateways",
    purpose: "Shows an earlier way to learn without sharing data.",
  },
  federated_non_iid: {
    name: "Older federated version, different gateways",
    purpose: "The same, when every gateway sees other attacks.",
  },
} as const;

export type ModelKind = keyof typeof MODEL_KINDS;

export function modelIdFor(dataset: string, task: "binary" | "multiclass", kind: ModelKind): string {
  return task === "binary" ? `${dataset}__${kind}` : `${dataset}__multiclass__${kind}`;
}
