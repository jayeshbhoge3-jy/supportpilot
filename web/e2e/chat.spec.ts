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
});
