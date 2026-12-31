import { useMemo } from 'react';
import { Select } from '@/components/ui/select';
import { useI18n } from '@/contexts/i18n-context';
import type { FormInstance } from '@/types/form';
import type { ModelPrompts } from '@/types/services';

// These are text conventions, not tokenizer-specific numeric IDs.
const textPresets = [
  { label: 'ChatML', stop: ['<|im_end|>', '<|endoftext|>'] },
  { label: 'Llama 3', stop: ['<|eot_id|>', '<|end_of_text|>'] },
  { label: 'Gemma', stop: ['<end_of_turn>', '<eos>'] },
  { label: 'EOS', stop: ['</s>'] },
];

export default function StopPresets({ form, prompts }: { form: FormInstance; prompts: ModelPrompts }) {
  const { t } = useI18n();
  const options = useMemo(() => {
    const generic = textPresets.map(({ label, stop }) => ({
      value: 'text/' + label, label, description: stop.join(' · '), stop, ids: [] as number[],
    }));
    const models = Object.entries(prompts).sort(([a], [b]) => a.localeCompare(b)).flatMap(([name, prompt]) => {
      const stop = (prompt.stop ?? []).filter(token => typeof token === 'string' && token.length);
      const ids = (prompt.stop_token_ids ?? []).map(String).filter(id => /^\d+$/.test(id))
        .map(Number).filter(Number.isSafeInteger);
      if (!stop.length && !ids.length) return [];
      return [{
        value: 'model/' + name, label: name, stop, ids,
        description: [...stop, ...ids].join(' · '),
      }];
    });
    return [...generic, ...models];
  }, [prompts]);

  // One-shot fill. The editable fields below stay the only source of submitted values.
  return (
    <div className="space-y-1">
      <Select
        showSearch
        allowClear={false}
        placeholder={t('registerModel.stopPreset')}
        options={options}
        onChange={value => {
          const preset = options.find(item => item.value === value);
          if (preset) form.setFieldsValue({ stop: [...preset.stop], stop_token_ids: [...preset.ids] });
        }}
      />
      <p className="text-xs text-muted-foreground">{t('registerModel.stopPresetHelp')}</p>
    </div>
  );
}
