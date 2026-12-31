/**
 * PURPOSE: One block of a page: a title, what it means, the content and an optional note below.
 */
interface PanelProps {
  title: string;
  description?: React.ReactNode;
  actions?: React.ReactNode;
  note?: React.ReactNode;
  children: React.ReactNode;
}

export function Panel({ title, description, actions, note, children }: PanelProps) {
  return (
    <section className="panel" aria-label={title}>
      <div className="panel-head">
        <div>
          <h3>{title}</h3>
          {description && <p>{description}</p>}
        </div>
        {actions}
      </div>
      {children}
      {note && <p className="panel-note">{note}</p>}
    </section>
  );
}
