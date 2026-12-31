/**
 * PURPOSE: The first block of every page: what the page shows, in one or two sentences.
 */
interface PageIntroProps {
  title: string;
  children: React.ReactNode;
  actions?: React.ReactNode;
}

export function PageIntro({ title, children, actions }: PageIntroProps) {
  return (
    <header className="page-intro">
      <div>
        <h2>{title}</h2>
        <p>{children}</p>
      </div>
      {actions && <div className="btn-row">{actions}</div>}
    </header>
  );
}
