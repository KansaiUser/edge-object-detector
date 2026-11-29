// Node-RED settings for the edgedet dashboard container (docs/dashboard.md).
// Only what differs from Node-RED's defaults is set here.

const adminHash = process.env.NODERED_ADMIN_PASSWORD_HASH;

module.exports = {
    flowFilePretty: true,
    uiPort: 1880,

    // Log in to the editor, but only when a password hash is configured. Recommended as
    // soon as port 1880 is reachable from other machines: the editor can run any code.
    // The dashboard itself (/dashboard) stays open; it only shows data.
    adminAuth: adminHash
        ? {
              type: "credentials",
              users: [
                  {
                      username: process.env.NODERED_ADMIN_USER || "admin",
                      password: adminHash,
                      permissions: "*",
                  },
              ],
          }
        : undefined,

    // Reconnect to the broker after 5 s instead of the default 15 s.
    mqttReconnectTime: 5000,

    // The flow uses no external npm modules in function nodes.
    functionExternalModules: false,

    logging: { console: { level: "info", metrics: false, audit: false } },
    diagnostics: { enabled: true, ui: false },
};
