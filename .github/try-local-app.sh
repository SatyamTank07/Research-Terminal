#!/bin/sh
# Starts the installed local app with a made-up key and checks that its page, its API and its database answer.
set -eu
export RESEARCH_TERMINAL_HOME="$HOME/.research-terminal"
(umask 077 && printf 'vck_made_up_for_this_test\n' >"$RESEARCH_TERMINAL_HOME/vercel-key")
"$HOME/.local/bin/research-terminal" --no-browser >app.out 2>&1 &
app=$!
trap 'kill $app 2>/dev/null || true; cat app.out' EXIT
tries=0
until port=$(cat "$RESEARCH_TERMINAL_HOME/running.port" 2>/dev/null) && [ -n "$port" ]; do
    tries=$((tries + 1))
    [ $tries -lt 120 ] && kill -0 $app || exit 1
    sleep 1
done
curl -fsS "http://localhost:$port/" | grep -q '<div id="root">'
curl -fsS "http://localhost:$port/health" | grep -q '"connected"'
curl -fsS "http://localhost:$port/local/account" | grep -q '"exists":false'
echo "The local app works."
