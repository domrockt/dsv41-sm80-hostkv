# shellcheck shell=bash
# Shared by the scripts in this directory: settings, messages, privileged commands.

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

die()  { echo "error: $*" >&2; exit 1; }
warn() { echo "warning: $*" >&2; }
need() { command -v "$1" >/dev/null 2>&1 || die "'$1' is required but was not found"; }

# Print the comment block at the top of a script as its help text.
usage() { awk 'NR > 1 && !/^#/ {exit} NR > 1 {sub(/^# ?/, ""); print}' "$1"; }

# Exported variables win over the file, so that `API_PORT=8001 scripts/launch.sh start` works.
load_settings() {
  local file=${ENV_FILE:-$REPO_DIR/.env} saved
  if [ ! -f "$file" ]; then
    [ -z "${ENV_FILE:-}" ] || die "settings file $file not found"
    warn "no .env found, using the defaults and the environment (cp .env.example .env)"
    return 0
  fi
  saved=$(export -p | sed 's/^declare -x /declare -gx /')
  # shellcheck disable=SC1090
  . "$file"
  eval "$saved"
}

# Run a command as root: directly, or through sudo without a prompt.
have_root() { [ "$(id -u)" = 0 ] || sudo -n true 2>/dev/null; }
as_root()   { if [ "$(id -u)" = 0 ]; then "$@"; else sudo -n "$@"; fi; }

gpu_count() { local -a g; IFS=, read -ra g <<<"${GPU_DEVICES:-0,1,2,3}"; echo "${#g[@]}"; }
