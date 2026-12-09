const assert = require('node:assert/strict')
const { test } = require('node:test')
const { handle, planIssue, planMaintenance } = require('./issue-triage.cjs')

const now = Date.parse('2026-07-01T00:00:00Z')
const oldIssue = {
  number: 42, state: 'open', labels: [], user: { type: 'User' },
  title: 'Bug: Ollama grounded run times out', updated_at: '2026-04-01T00:00:00Z',
}

test('older open issues receive category labels and stale in one update', () => {
  assert.deepEqual(planMaintenance(oldIssue, now),
    ['bug', 'server: Ollama', 'area: grounded', 'area: performance', 'stale'])
  for (const exempt of [
    { assignees: [{ login: 'maintainer' }] },
    { milestone: { title: 'next' } },
    { labels: [{ name: 'keep-open' }] },
    { title: 'Security issue in Ollama' },
    { updated_at: '2026-06-30T00:00:00Z' },
  ]) {
    assert.ok(!planMaintenance({ ...oldIssue, ...exempt }, now).includes('stale'))
  }
  assert.deepEqual(planMaintenance({ ...oldIssue, pull_request: {} }, now), [])
  assert.deepEqual(planMaintenance({ ...oldIssue, state: 'closed' }, now), [])
})

test('issue form fields drive labels and missing-detail requests', () => {
  const form = (fields) => Object.entries(fields).map(([k, v]) => `### ${k}\n\n${v}`).join('\n\n')
  const complete = planIssue({
    ...oldIssue, title: '[Bug] Wrong text layer',
    body: form({
      'What happened': 'Text is shifted.', 'Steps to reproduce': '1. Run the CLI.',
      'local-llm-pdf-ocr version or commit': 'v0.3.0', Interface: 'Web UI',
      'OCR engine': 'Hybrid (default)', 'LLM server': 'LM Studio', 'Vision model': 'allenai/olmocr-2-7b',
    }),
  })
  assert.deepEqual(complete, {
    labels: ['bug', 'server: LM Studio', 'model: olmOCR', 'area: web UI', 'area: output'], requests: [],
  })
  const sparse = planIssue({ ...oldIssue, title: 'OCR crashes', body: 'It crashes.' })
  assert.deepEqual(sparse.labels, ['bug'])
  assert.equal(sparse.requests.length, 3)
})

test('bulk maintenance previews without writes and refreshes candidates before applying labels', async () => {
  const writes = []
  const github = {
    paginate: {
      async *iterator(_method, params) {
        assert.equal(params.state, 'open')
        assert.equal(params.direction, 'asc')
        yield { data: [oldIssue] }
      },
    },
    rest: { issues: {
      get: async () => ({ data: { ...oldIssue, updated_at: new Date().toISOString() } }),
      getLabel: async () => ({}),
      addLabels: async ({ labels }) => { writes.push(labels) },
    } },
  }
  const args = {
    github,
    context: {
      repo: { owner: 'example', repo: 'local-llm-pdf-ocr' }, eventName: 'workflow_dispatch',
      payload: { inputs: { issue_number: '0', dry_run: 'true' } },
    },
    core: { info() {} },
  }
  await handle(args)
  assert.deepEqual(writes, [])
  args.context.payload.inputs.dry_run = 'false'
  await handle(args)
  assert.deepEqual(writes, [['bug', 'server: Ollama', 'area: grounded', 'area: performance']])
})

test('a human issue comment clears stale without posting or adding labels', async () => {
  const removals = []
  const args = {
    github: { rest: { issues: {
      get: async () => ({ data: { ...oldIssue, labels: [{ name: 'stale' }] } }),
      removeLabel: async ({ name }) => { removals.push(name) },
    } } },
    context: {
      repo: { owner: 'example', repo: 'local-llm-pdf-ocr' }, eventName: 'issue_comment',
      payload: { issue: { number: 42 }, comment: { user: { type: 'Bot' } } },
    },
  }
  await handle(args)
  assert.deepEqual(removals, [])
  args.context.payload.comment.user.type = 'User'
  await handle(args)
  assert.deepEqual(removals, ['stale'])
})
