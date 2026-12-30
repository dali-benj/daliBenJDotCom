/** Whole seconds left until a deadline, updated once per second. Used for the Retry-After wait after HTTP 429 (REQ-UI-006). */

import { useEffect, useState } from "preact/hooks";

export function secondsUntil(deadlineMs: number | null, nowMs: number): number {
  return deadlineMs === null ? 0 : Math.max(0, Math.ceil((deadlineMs - nowMs) / 1000));
}

export function useCountdown(deadlineMs: number | null): number {
  const [remaining, setRemaining] = useState(() => secondsUntil(deadlineMs, Date.now()));

  useEffect(() => {
    setRemaining(secondsUntil(deadlineMs, Date.now()));
    if (deadlineMs === null) {
      return;
    }
    const timer = window.setInterval(() => {
      const left = secondsUntil(deadlineMs, Date.now());
      setRemaining(left);
      if (left === 0) {
        window.clearInterval(timer);
      }
    }, 1000);
    return () => window.clearInterval(timer);
  }, [deadlineMs]);

  return remaining;
}
