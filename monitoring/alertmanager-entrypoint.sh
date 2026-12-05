#!/bin/sh
set -eu
WEBHOOK="${SLACK_WEBHOOK_URL:-http://127.0.0.1:9999/disabled}"
sed "s|\${SLACK_WEBHOOK_URL}|${WEBHOOK}|g" /etc/alertmanager/alertmanager.yml.tmpl > /tmp/alertmanager.yml
exec /bin/alertmanager --config.file=/tmp/alertmanager.yml --storage.path=/alertmanager
