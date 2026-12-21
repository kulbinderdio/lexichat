import { describe, it, expect } from "vitest";
import { describeSecret } from "../secrets";

// The key prompt said only "auth / bearer_token", which four services shared. It names the service.
const settings = {
  servers: [{ id: "srv1", name: "Groq", provider: "openai", baseUrl: "https://x", apiKey: "keychain:settings/servers/srv1/apiKey" }],
  profiles: [{ id: "p1", name: "Parliament", toolAuthOverrides: { map1: { type: "bearer", bearer_token: "keychain:settings/profiles/p1/toolAuthOverrides/map1/bearer_token" } } }],
  toolRegistry: {
    openapiSpecs: [{ id: "oak1", title: "Oak Curriculum API" }],
    sparqlEndpoints: [],
    mcpServers: [{ id: "hf1", name: "Huggingface", env: { HF_TOKEN: "keychain:settings/toolRegistry/mcpServers/hf1/env/HF_TOKEN" } }, { id: "map1", name: "MapBox" }],
  },
};

describe("naming the key LexiChat asks for", () => {
  it("names the service and what kind it is", () => {
    expect(describeSecret("keychain:settings/toolRegistry/mcpServers/map1/auth/bearer_token", settings)).toBe("MapBox (MCP server): bearer token");
    expect(describeSecret("keychain:settings/toolRegistry/openapiSpecs/oak1/auth/bearer_token", settings)).toBe("Oak Curriculum API (OpenAPI service): bearer token");
    expect(describeSecret("keychain:settings/servers/srv1/apiKey", settings)).toBe("Groq (model server): API key");
    expect(describeSecret("keychain:settings/toolRegistry/mcpServers/hf1/env/HF_TOKEN", settings)).toBe("Huggingface (MCP server): HF_TOKEN");
  });

  it("names the service behind a profile's own key, and the profile", () => {
    expect(describeSecret("keychain:settings/profiles/p1/toolAuthOverrides/map1/bearer_token", settings)).toBe("MapBox (MCP server, Parliament profile): bearer token");
  });

  it("gives nothing it can't place, so the short name is kept", () => {
    expect(describeSecret("keychain:settings/toolRegistry/mcpServers/gone/auth/bearer_token", settings)).toBeNull();
    expect(describeSecret("keychain:jobs/j1/auth/bearer_token", settings)).toBeNull();
    expect(describeSecret("not a reference", settings)).toBeNull();
  });
});
