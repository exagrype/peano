#!/usr/bin/env bash
# run-on-session-end.sh: SessionEnd hook of the skill peano:cpp-outsourcing-audit.
#
# Registered in .claude/settings.json as
#   "$CLAUDE_PROJECT_DIR"/.claude/skills/cpp-outsourcing-audit/run-on-session-end.sh
# (the folder is linked into .claude/skills/ by documentation/load-skills.sh).
#
# When a background job ends, the hook starts a headless Claude session which runs
# the audit and detaches from it, so the hook returns within its timeout. It skips
#  - the audit sessions themselves (marked by CPP_OUTSOURCING_AUDIT=1), as
#    every audit would otherwise trigger the next one, and
#  - interactive sessions (CLAUDE_JOB_DIR unset).
#
# The audit prints its report on the terminal. A session started by this hook has
# no terminal, so its output, i.e. the report, goes into
# .claude/reports/cpp-outsourcing-audit-<date>-<time>.log. Every decision of the
# hook goes into .claude/reports/cpp-outsourcing-audit-hook.log.
set -u

root="${CLAUDE_PROJECT_DIR:-$(git rev-parse --show-toplevel 2>/dev/null || pwd)}"
reports="$root/.claude/reports"
mkdir -p "$reports"
hook_log="$reports/cpp-outsourcing-audit-hook.log"

# The hook gets a JSON object on stdin; we need the field reason only.
input="$(cat)"
reason="$(printf '%s' "$input" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("reason","other"))' 2>/dev/null || echo other)"

log() {
  echo "$(date '+%F %T') reason=$reason $1" >>"$hook_log"
}

if [ "${CPP_OUTSOURCING_AUDIT:-0}" = "1" ]; then
  log "skip: audit session itself"
  exit 0
fi

if [ -z "${CLAUDE_JOB_DIR:-}" ]; then
  log "skip: not a background job"
  exit 0
fi

claude_binary="$(command -v claude || echo "$HOME/.local/bin/claude")"
run_log="$reports/cpp-outsourcing-audit-$(date '+%F-%H%M%S').log"

log "start audit"
cd "$root" || exit 0
CPP_OUTSOURCING_AUDIT=1 setsid nohup "$claude_binary" -p "/peano:cpp-outsourcing-audit" \
  --allowedTools "Bash Read Grep Glob" \
  </dev/null >"$run_log" 2>&1 &
exit 0
