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

    await page.getByTestId("composer").fill("What is your return window?");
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
});
