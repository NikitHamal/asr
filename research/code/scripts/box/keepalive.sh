#!/bin/bash
# idle-timeout prevention independent of any notebook session: touch + local + public-URL HTTP pings every 60 s
U=$(cat /tmp/molab_url); T=$(cat /tmp/molab_token)
while true; do date +%s > /work/heartbeat2; curl -s -m 10 -o /dev/null http://127.0.0.1:2718/ ; curl -s -m 15 -o /dev/null "${U}?access_token=$T"; sleep 60; done
