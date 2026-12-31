export function isRemoteHubSpec(value: unknown) {
  const spec = value as Record<string, unknown> | undefined;
  return spec?.model_hub === 'huggingface' && !spec.model_uri &&
    typeof spec.model_id === 'string' && spec.model_id.includes('/');
}

export function getRemoteHubSpec(model: Record<string, unknown>): Record<string, unknown> | undefined {
  return Array.isArray(model.model_specs) ? model.model_specs.find(isRemoteHubSpec) : undefined;
}

// Transfer only across client-side navigation. Never persist repository metadata in browser storage.
export type Draft = { kind: 'draft'; model_type: string; model: Record<string, unknown> };
let pending: Draft | undefined;
export function prepareDraft(draft: Draft) {
  const spec = getRemoteHubSpec(draft.model);
  if (spec && typeof spec.model_size_in_billions === 'string') {
    spec.model_size_in_billions = spec.model_size_in_billions.replace('_', '.');
  }
  pending = draft;
}
export function peekDraft() { return pending; }
export function clearDraft(draft: Draft) {
  if (pending === draft) pending = undefined;
}
