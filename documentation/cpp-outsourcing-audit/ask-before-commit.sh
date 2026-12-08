#!/usr/bin/env bash
# ask-before-commit.sh: PreToolUse hook (matcher Bash) of the skill peano:cpp-outsourcing-audit.
#
# Registered in .claude/settings.json as
#   "$CLAUDE_PROJECT_DIR"/.claude/skills/cpp-outsourcing-audit/ask-before-commit.sh
#
# The first git commit of a session is blocked once, and Claude is told to ask the user
# whether to run the audit first. The block is remembered per session (marker file in
# $TMPDIR), so the commit goes through once Claude retries it, whatever the answer was.
# The hook stays silent in the audit sessions themselves (CPP_OUTSOURCING_AUDIT=1) and for
# all other commands.
set -u

input="$(cat)"
read -r session_id command_contains_commit < <(printf '%s' "$input" | python3 -c '
import json, re, sys
data = json.load(sys.stdin)
command = data.get("tool_input", {}).get("command", "")
print(data.get("session_id", "unknown"), int(bool(re.search(r"\bgit\s+(-C\s+\S+\s+)?commit\b", command))))
' 2>/dev/null || echo "unknown 0")

[ "${CPP_OUTSOURCING_AUDIT:-0}" = "1" ] && exit 0
[ "$command_contains_commit" = "1" ] || exit 0

marker="${TMPDIR:-/tmp}/peano-cpp-outsourcing-audit-asked-$session_id"
[ -e "$marker" ] && exit 0
touch "$marker"

cat <<'EOF'
{"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": "Before the first commit of this session, ask the user (AskUserQuestion) whether to run the C++ outsourcing audit (/peano:cpp-outsourcing-audit) first. If yes, run the skill and show its report, then commit. If no, simply retry the same commit: this hook asks only once per session."}}
EOF
exit 0
