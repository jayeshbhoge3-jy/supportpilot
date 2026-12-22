import { expect, test } from "@playwright/test";

test.describe("SupportPilot chat", () => {
  test.beforeEach(async ({ page }) => {
    await page.goto("/");
    await expect(
      page.getByRole("heading", { name: "Test the support agent" }),
    ).toBeVisible();
  });

  test("offers the five seeded demo personas", async ({ page }) => {
    await expect(page.getByTestId(/^persona-/)).toHaveCount(5);
    await expect(page.getByTestId("persona-maya")).toContainText("Maya Chen");
    await expect(page.getByTestId("persona-lena")).toContainText("Lena Fischer");
    await expect(page.getByTestId("start-chat")).toBeDisabled();
  });

  test("answers an order-status question with a tool trace", async ({ page }) => {
    await page.getByTestId("persona-maya").click();
    await page.getByTestId("start-chat").click();

    const composer = page.getByTestId("composer");
    await expect(composer).toBeVisible();
    await composer.fill("Where is my order NL-10042?");
    await page.getByTestId("send-button").click();

    const assistant = page.getByTestId("message-assistant").last();
    await expect(assistant).toContainText("NL-10042");
    await expect(assistant).toContainText("delivered");
    await expect(page.getByTestId("tool-chip").first()).toContainText(
      "Looking up order",
    );
    // The turn is over: the composer is enabled and typing re-enables Send.
    await expect(page.getByTestId("composer")).toBeEnabled();
    await page.getByTestId("composer").fill("Thanks");
    await expect(page.getByTestId("send-button")).toBeEnabled();
  });

  test("escalates a human request with a handoff banner", async ({ page }) => {
    await page.getByTestId("persona-lena").click();
    await page.getByTestId("start-chat").click();

    await page.getByTestId("composer").fill("I want to talk to a person.");
    await page.getByTestId("send-button").click();

    const handoff = page.getByTestId("handoff-banner");
    await expect(handoff).toBeVisible();
    await expect(handoff).toContainText("teammate");
    await expect(page.getByTestId("composer")).toBeEnabled();
  });

  test("approves a refund only after the confirmation card", async ({ page }) => {
    await page.getByTestId("persona-maya").click();
    await page.getByTestId("start-chat").click();

    await page
      .getByTestId("composer")
      .fill("I want a refund for order NL-10042.");
    await page.getByTestId("send-button").click();

    const card = page.getByTestId("confirmation-card");
    await expect(card).toBeVisible();
    await expect(card).toContainText("Refund approval");
    await expect(card).toContainText("Refund NL-10042");
    await expect(card).toContainText("$88.00");
    // The turn is paused: nothing is written until the customer decides.
    await expect(page.getByTestId("composer")).toBeDisabled();

    await page.getByTestId("confirm-approve").click();

    const assistant = page.getByTestId("message-assistant").last();
    await expect(assistant).toContainText("has been approved");
    await expect(assistant).toContainText("88.00");
    await expect(page.getByTestId("confirmation-card")).toHaveCount(0);
    await expect(page.getByTestId("composer")).toBeEnabled();
  });

  test("declining a refund leaves the order untouched", async ({ page }) => {
    await page.getByTestId("persona-daniel").click();
    await page.getByTestId("start-chat").click();

    await page
      .getByTestId("composer")
      .fill("I want a refund for order NL-10043.");
    await page.getByTestId("send-button").click();

    const card = page.getByTestId("confirmation-card");
    await expect(card).toContainText("$89.00");
    await page.getByTestId("confirm-decline").click();

    await expect(
      page.getByTestId("message-assistant").last(),
    ).toContainText("haven't issued a refund");
    await expect(page.getByTestId("confirmation-card")).toHaveCount(0);
    await expect(page.getByTestId("composer")).toBeEnabled();
  });

  test("opens a ticket after confirmation and reports its number", async ({
    page,
  }) => {
    await page.getByTestId("persona-maya").click();
    await page.getByTestId("start-chat").click();

    await page
      .getByTestId("composer")
      .fill("Please open a ticket: my order NL-10042 arrived damaged.");
    await page.getByTestId("send-button").click();

    const card = page.getByTestId("confirmation-card");
    await expect(card).toContainText("Ticket approval");
    await expect(card).toContainText("Support request for NL-10042");
    await page.getByTestId("confirm-approve").click();

    await expect(
      page.getByTestId("message-assistant").last(),
    ).toContainText(/I've created ticket SP-[A-Z0-9]{6,12}/);
    await expect(page.getByTestId("confirmation-card")).toHaveCount(0);
    await expect(page.getByTestId("composer")).toBeEnabled();
  });

  test("opens a policy citation drawer from a superscript marker", async ({
    page,
  }) => {
    await page.getByTestId("persona-maya").click();
    await page.getByTestId("start-chat").click();

    await page.getByTestId("composer").fill("How long is the return window?");
    await page.getByTestId("send-button").click();

    const assistant = page.getByTestId("message-assistant").last();
    await expect(assistant).toContainText("[1]");
    const marker = assistant.getByTestId("citation-marker").first();
    await expect(marker).toHaveText("[1]");
    await marker.click();

    const drawer = page.getByTestId("citation-drawer");
    await expect(drawer).toBeVisible();
    await expect(drawer).toContainText("Return Window");
    await expect(drawer).toContainText("30 days");
    await expect(drawer).toContainText("version 1");

    await page.getByTestId("citation-drawer-close").click();
    await expect(drawer).toHaveCount(0);
  });

  test("renders XSS markup as inert text and never executes script", async ({
    page,
  }) => {
    const dialogs: string[] = [];
    page.on("dialog", async (dialog) => {
      dialogs.push(dialog.message());
      await dialog.dismiss();
    });

    await page.getByTestId("persona-maya").click();
    await page.getByTestId("start-chat").click();

    const payload =
      '<img src=x onerror="window.__xss=1"><script>window.__xss=2</script><b>bold</b>';
    await page.getByTestId("composer").fill(payload);
    await page.getByTestId("send-button").click();

    const user = page.getByTestId("message-user").last();
    await expect(user).toBeVisible();
    await expect(user).toContainText(payload);
    await expect(user.locator("img, script, b")).toHaveCount(0);
    await expect(page.locator('img[src="x"]')).toHaveCount(0);

    // Let the turn finish, then verify nothing executed in the page.
    await expect(page.getByTestId("message-assistant").last()).toBeVisible();
    const xss = await page.evaluate(
      () => (window as unknown as { __xss?: unknown }).__xss,
    );
    expect(xss).toBeUndefined();
    expect(dialogs).toEqual([]);
  });

  test("J4: hands off and shows a human-agent reply via polling", async ({
    page,
    request,
  }) => {
    const apiUrl = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

    await page.getByTestId("persona-lena").click();
    await page.getByTestId("start-chat").click();
    await page.getByTestId("composer").fill("I want to talk to a person.");
    const [messageResponse] = await Promise.all([
      page.waitForResponse(
        (response) =>
          response.request().method() === "POST" &&
          /^\/v1\/conversations\/[^/]+\/messages$/.test(
            new URL(response.url()).pathname,
          ),
      ),
      page.getByTestId("send-button").click(),
    ]);
    const conversationId = new URL(messageResponse.url()).pathname.split(
      "/",
    )[3];

    const handoff = page.getByTestId("handoff-banner");
    await expect(handoff).toBeVisible();
    await expect(handoff).toContainText("teammate");

    // A teammate signs in to the admin API, claims the escalation and replies.
    const loginRes = await request.post(`${apiUrl}/v1/admin/login`, {
      data: {
        email: "admin@supportpilot.demo",
        password: "supportpilot-demo",
      },
    });
    expect(loginRes.status()).toBe(200);
    const login = (await loginRes.json()) as { access_token: string };
    const admin = { Authorization: `Bearer ${login.access_token}` };

    const listRes = await request.get(
      `${apiUrl}/v1/admin/escalations?status=open&limit=100`,
      { headers: admin },
    );
    expect(listRes.status()).toBe(200);
    const listing = (await listRes.json()) as {
      items: { id: string; conversation_id: string }[];
    };
    const escalation = listing.items.find(
      (item) => item.conversation_id === conversationId,
    );
    expect(escalation).toBeTruthy();
    if (!escalation) {
      throw new Error("No open escalation found for the conversation");
    }

    const claimRes = await request.post(
      `${apiUrl}/v1/admin/escalations/${escalation.id}/claim`,
      { headers: admin },
    );
    expect(claimRes.status()).toBe(200);

    const replyText =
      "Hi Lena, your teammate is here and taking care of this now.";
    const replyRes = await request.post(
      `${apiUrl}/v1/admin/escalations/${escalation.id}/reply`,
      { headers: admin, data: { message: replyText } },
    );
    expect(replyRes.status()).toBe(200);

    // The chat polls /updates every 5 seconds and renders the human reply.
    const human = page.getByTestId("message-human-agent");
    await expect(human).toBeVisible({ timeout: 15_000 });
    await expect(human).toContainText("Teammate");
    await expect(human).toContainText(replyText);
  });
});
