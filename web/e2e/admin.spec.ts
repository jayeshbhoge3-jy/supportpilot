import { expect, test } from "@playwright/test";

test.describe("Admin console and accessibility", () => {
  test("admin signs in, inspects escalation transcript, deep-links to run waterfall, and switches tabs", async ({
    page,
  }) => {
    const adminId = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa";
    const escId = "11111111-1111-4111-8111-111111111111";
    const convId = "22222222-2222-4222-8222-222222222222";
    const runId = "33333333-3333-4333-8333-333333333333";
    const docId = "44444444-4444-4444-8444-444444444444";
    const evalId = "55555555-5555-4555-8555-555555555555";
    const now = "2026-12-23T10:00:00Z";

    let escStatus: "open" | "claimed" | "resolved" = "open";

    await page.route("**/v1/admin/**", async (route) => {
      const url = new URL(route.request().url());
      const path = url.pathname;
      const method = route.request().method();

      if (path === "/v1/admin/login" && method === "POST") {
        const mockJwtPayload = Buffer.from(JSON.stringify({ exp: 4_700_000_000 })).toString("base64url");
        await route.fulfill({
          json: {
            access_token: `header.${mockJwtPayload}.sig`,
            expires_at: "2099-01-01T00:00:00Z",
            admin: {
              id: adminId,
              email: "admin@northlane.example",
              display_name: "Alex Admin",
              role: "admin",
            },
          },
        });
        return;
      }

      if (path === "/v1/admin/escalations" && method === "GET") {
        await route.fulfill({
          json: {
            items: [
              {
                id: escId,
                conversation_id: convId,
                run_id: runId,
                reason_code: "refund_over_limit",
                summary: "Wanted: $420 refund for monitor NL-10045.",
                status: escStatus,
                assigned_admin: escStatus === "open" ? null : adminId,
                claimed_at: escStatus === "open" ? null : now,
                resolved_at: escStatus === "resolved" ? now : null,
                resolution_note: escStatus === "resolved" ? "Issued store credit." : null,
                created_at: now,
              },
            ],
          },
        });
        return;
      }

      if (path === `/v1/admin/conversations/${convId}/messages`) {
        await route.fulfill({
          json: {
            items: [
              {
                id: "m1",
                role: "user",
                content: "My email is <EMAIL_1>, please refund order NL-10045.",
                citations: [],
                run_id: runId,
                created_at: now,
              },
            ],
          },
        });
        return;
      }

      if (path === `/v1/admin/escalations/${escId}/claim` && method === "POST") {
        escStatus = "claimed";
        await route.fulfill({
          json: {
            id: escId,
            conversation_id: convId,
            run_id: runId,
            reason_code: "refund_over_limit",
            summary: "Wanted: $420 refund for monitor NL-10045.",
            status: "claimed",
            assigned_admin: adminId,
            claimed_at: now,
            resolved_at: null,
            resolution_note: null,
            created_at: now,
          },
        });
        return;
      }

      if (path === `/v1/admin/escalations/${escId}/reply` && method === "POST") {
        await route.fulfill({
          json: {
            id: "m2",
            role: "human_agent",
            content: "Reviewing your monitor return now.",
            citations: [],
            run_id: null,
            created_at: now,
          },
        });
        return;
      }

      if (path === `/v1/admin/escalations/${escId}/resolve` && method === "POST") {
        escStatus = "resolved";
        await route.fulfill({
          json: {
            id: escId,
            conversation_id: convId,
            run_id: runId,
            reason_code: "refund_over_limit",
            summary: "Wanted: $420 refund for monitor NL-10045.",
            status: "resolved",
            assigned_admin: adminId,
            claimed_at: now,
            resolved_at: now,
            resolution_note: "Issued store credit.",
            created_at: now,
          },
        });
        return;
      }

      if (path === "/v1/admin/runs" && method === "GET") {
        await route.fulfill({
          json: {
            items: [
              {
                id: runId,
                conversation_id: convId,
                status: "escalated",
                intent: "refund_request",
                confidence: 0.9,
                sentiment: "neutral",
                escalated: true,
                latency_ms: 410,
                ttft_ms: 120,
                prompt_tokens: 140,
                completion_tokens: 45,
                cost_usd_shadow: "0.000120",
                config_hash: "cfg-1234",
                langfuse_trace_id: "trace-abc-123",
                error_code: null,
                started_at: now,
                ended_at: now,
              },
            ],
            next_cursor: null,
          },
        });
        return;
      }

      if (path === `/v1/admin/runs/${runId}` && method === "GET") {
        await route.fulfill({
          json: {
            id: runId,
            conversation_id: convId,
            status: "escalated",
            intent: "refund_request",
            confidence: 0.9,
            sentiment: "neutral",
            escalated: true,
            latency_ms: 410,
            ttft_ms: 120,
            prompt_tokens: 140,
            completion_tokens: 45,
            cost_usd_shadow: "0.000120",
            config_hash: "cfg-1234",
            langfuse_trace_id: "trace-abc-123",
            error_code: null,
            started_at: now,
            ended_at: now,
            steps: [
              { ordinal: 0, node: "sanitize", duration_ms: 4, payload: { pii_masked: 1 } },
              { ordinal: 1, node: "classify", duration_ms: 150, payload: { intent: "refund_request" } },
              { ordinal: 2, node: "tool_agent", duration_ms: 210, payload: { tool_iterations: 1 } },
            ],
            tool_calls: [
              {
                tool_name: "check_refund_eligibility",
                outcome: "ok",
                duration_ms: 18,
                deny_reason: null,
                args_masked: { order_number: "NL-10045" },
                result_masked: { eligible: false, needs_human: true },
              },
            ],
            chunks: [],
            scores: { c_intent: 0.9, c_evidence: 1.0, c_verify: 1.0, combined: 0.96 },
          },
        });
        return;
      }

      if (path === "/v1/admin/kb/documents" && method === "GET") {
        await route.fulfill({
          json: {
            items: [
              {
                id: docId,
                source_path: "kb/returns.md",
                title: "Returns",
                version: 1,
                status: "active",
                chunk_count: 3,
                content_hash: "hash1",
                created_at: now,
              },
            ],
          },
        });
        return;
      }

      if (path === "/v1/admin/evals" && method === "GET") {
        await route.fulfill({
          json: {
            items: [
              {
                id: evalId,
                suite: "deterministic",
                dataset_version: "v1",
                config_hash: "cfg-1234",
                git_sha: "abc1234",
                status: "completed",
                summary: { layer_b: { pass_rate: 1.0 } },
                started_at: now,
                ended_at: now,
              },
            ],
          },
        });
        return;
      }

      if (path === `/v1/admin/evals/${evalId}` && method === "GET") {
        await route.fulfill({
          json: {
            id: evalId,
            suite: "deterministic",
            dataset_version: "v1",
            config_hash: "cfg-1234",
            git_sha: "abc1234",
            status: "completed",
            summary: { layer_b: { pass_rate: 1.0 } },
            started_at: now,
            ended_at: now,
            results: [{ case_id: "pol-001", metric: "pass", score: 1.0, passed: true, detail: {} }],
          },
        });
        return;
      }

      await route.fulfill({ status: 404, json: { detail: "Unhandled mock route" } });
    });

    await page.goto("/admin");
    await expect(page.getByTestId("admin-login-form")).toBeVisible();
    await page.getByTestId("admin-email").fill("admin@northlane.example");
    await page.getByTestId("admin-password").fill("secret-pass");
    await page.getByTestId("admin-login-submit").click();

    await expect(page.getByTestId("admin-tabs")).toBeVisible();
    await expect(page.getByTestId("escalation-transcript")).toContainText("<EMAIL_1>");

    await page.getByTestId("escalation-claim").click();
    await page.getByTestId("escalation-reply-input").fill("Reviewing your monitor return now.");
    await page.getByTestId("escalation-reply-submit").click();

    await page.getByTestId("escalation-inspect-run").click();
    await expect(page.getByTestId("run-detail")).toBeVisible();
    await expect(page.getByTestId("waterfall-step-0")).toContainText("sanitize");
    await expect(page.getByTestId("run-tool-calls")).toContainText("check_refund_eligibility");

    await page.getByTestId("admin-tab-kb").click();
    await expect(page.getByTestId("kb-table")).toContainText("kb/returns.md");

    await page.getByTestId("admin-tab-evals").click();
    await expect(page.getByTestId("evals-summary")).toBeVisible();
    await expect(page.getByTestId("evals-results-table")).toContainText("pol-001");
  });

  test("customer workspace meets keyboard and landmark accessibility checks", async ({ page }) => {
    await page.goto("/");
    const skipLink = page.getByRole("link", { name: "Skip to main content" });
    await expect(skipLink).toHaveAttribute("href", "#main-content");
    await expect(page.locator("#main-content")).toBeVisible();

    await page.getByTestId("recruiter-mode-toggle").click();
    const drawer = page.getByTestId("recruiter-drawer");
    await expect(drawer).toBeVisible();
    await expect(drawer.getByRole("dialog")).toHaveAttribute("aria-modal", "true");
    await page.keyboard.press("Escape");
    await expect(drawer).toHaveCount(0);
  });
});
