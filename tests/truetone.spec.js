import { test, expect } from '@playwright/test';

const FRONTEND_URL = process.env.TEST_FRONTEND_URL || 'http://localhost:5173';

test('TRUETONE loads, shows API ONLINE, switches to Telugu/Hindi & Elder Shield Mode, and opens EER & Auth modals', async ({ page }) => {
  await page.goto(FRONTEND_URL);

  // Verify main SOC UI loads and API status is ONLINE
  await expect(page.getByText('TRUETONE', { exact: true })).toBeVisible();
  await expect(page.getByText('API: ONLINE')).toBeVisible({ timeout: 15000 });

  // Open Model EER & Metrics modal and verify real measured metrics render
  await page.getByTitle('View Measured Model EER & Evaluation').click();
  await expect(page.getByText('Measured Anti-Spoofing Model Evaluation')).toBeVisible();
  await expect(page.getByText('DualBranchAntiSpoofCNN (MFCC + Log-Mel Spectrogram)')).toBeVisible();
  await page.keyboard.press('Escape').catch(() => {});
  // Close modal via its X button
  await page.locator('div.fixed button').first().click();

  // Open RBAC Auth modal and sign in as Administrator
  await page.getByTitle('Sign In / Role & Audit Access').click();
  await expect(page.getByText('RBAC Security & Access Control')).toBeVisible();
  await page.getByText('Administrator').first().click();
  await expect(page.getByText('admin (Administrator)')).toBeVisible({ timeout: 10000 });

  // Switch language to Telugu and toggle Elder Shield Mode
  await page.getByLabel('Language').selectOption('te');
  await page.getByTitle('Toggle Accessible Elder Shield Mode').click();
  await expect(page.getByText('కాల్ వాయిస్‌ను లైవ్‌లో తనిఖీ చేయండి')).toBeVisible();

  // Switch language to Hindi inside Elder Shield Mode
  await page.getByRole('button', { name: 'हिन्दी' }).click();
  await expect(page.getByText('कॉल की आवाज़ लाइव जांचें')).toBeVisible();
});

test('Jury Demo Center opens from Sidebar, switches sections, and launches Presentation Mode', async ({ page }) => {
  await page.goto(FRONTEND_URL);
  await expect(page.getByText('API: ONLINE')).toBeVisible({ timeout: 15000 });

  await page.getByRole('button', { name: /Jury Demo Center/i }).click();
  await expect(page.getByText('INTERACTIVE JURY DEMO CENTER')).toBeVisible();

  await page.getByRole('button', { name: /2\. Anti-Spoofing & EER/i }).click();
  await expect(page.getByText('Measured Unseen Test Metrics')).toBeVisible({ timeout: 10000 });

  await page.getByRole('button', { name: /START JURY PRESENTATION/i }).click();
  await expect(page.getByText(/TRUETONE JURY PRESENTATION • SLIDE 1/i)).toBeVisible();
  await page.getByRole('button', { name: /Next/i }).click();
  await expect(page.getByText('System Architecture Flowchart')).toBeVisible();
  await page.getByRole('button', { name: /Exit Presentation/i }).click();
});
