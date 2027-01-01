const MESSAGES: Record<string, string> = {
  wrong: "That password is not correct.",
  setup: "No password has been set for this site yet.",
};

export default async function Login({ searchParams }: { searchParams: Promise<{ error?: string; next?: string }> }) {
  const { error, next } = await searchParams;
  return (
    <main className="flex min-h-screen items-center justify-center px-6">
      <form method="post" action="/api/login" className="w-full max-w-sm rounded-xl border border-line bg-panel p-6">
        <h1 className="text-base font-semibold text-ink">Aura Evaluation</h1>
        <p className="mt-1 text-sm text-muted">This site is private. Enter the password to continue.</p>
        <label htmlFor="password" className="mt-5 block text-xs font-medium text-ink-2">
          Password
        </label>
        <input
          id="password"
          name="password"
          type="password"
          required
          autoFocus
          autoComplete="current-password"
          className="mt-1.5 w-full rounded-md border border-line-strong bg-panel px-3 py-2 text-sm text-ink outline-none focus:border-ink"
        />
        {next ? <input type="hidden" name="next" value={next} /> : null}
        {error && MESSAGES[error] ? (
          <p role="alert" className="mt-3 rounded-md bg-danger-soft px-3 py-2 text-sm text-danger">
            {MESSAGES[error]}
          </p>
        ) : null}
        <button type="submit" className="mt-5 w-full rounded-md bg-ink px-3 py-2 text-sm font-medium text-white hover:bg-ink-2">
          Continue
        </button>
      </form>
    </main>
  );
}
