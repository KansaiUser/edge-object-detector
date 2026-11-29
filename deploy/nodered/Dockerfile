# Node-RED with FlowFuse Dashboard 2.0, for the edgedet dashboard (docs/dashboard.md).
# The flow itself is not baked in: compose.yaml mounts flows/ from the repository, so changes
# made in the Node-RED editor are saved straight back into flows/detections-dashboard.json.

ARG NODE_RED_VERSION=5.0.10
FROM nodered/node-red:${NODE_RED_VERSION}

# Pinned like everything else; update deliberately and re-test the flow.
ARG DASHBOARD_VERSION=1.37.0
RUN npm install --no-fund --no-audit --no-update-notifier --save-exact \
        "@flowfuse/node-red-dashboard@${DASHBOARD_VERSION}"

COPY settings.js /usr/src/node-red/edgedet-settings.js
CMD ["--settings", "/usr/src/node-red/edgedet-settings.js"]
