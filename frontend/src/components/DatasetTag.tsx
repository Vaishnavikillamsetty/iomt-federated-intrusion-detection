import { datasetInfo } from "../datasets";

/** A coloured mark and the dataset name. The name is always there, so colour is never the only sign. */
export function DatasetTag({ id }: { id: string }) {
  const dataset = datasetInfo(id);
  return (
    <span className="dataset-tag">
      <span className="swatch" style={{ background: dataset.color }} aria-hidden="true" />
      {dataset.name}
    </span>
  );
}
