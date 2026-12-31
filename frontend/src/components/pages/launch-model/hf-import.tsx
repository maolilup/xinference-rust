'use client';

import { useState } from 'react';
import { useRouter } from 'next/navigation';
import request from '@/lib/request';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle, DialogTrigger } from '@/components/ui/dialog';
import { useI18n } from '@/contexts/i18n-context';
import { useMenuAuth } from '@/hooks/use-menu-auth';
import { prepareDraft, type Draft } from '../register-model/hf-spec';

type Card = { model_name: string; model_type: string; is_builtin: boolean };
type Options = { kind: 'options'; reference: string; files: string[]; text: boolean };
type Choices = Options | { kind: 'existing'; matches: Card[] };

export default function HfImport({ onCard }: { onCard: (card: Card) => void }) {
  const { t } = useI18n();
  const { canRegisterModel } = useMenuAuth();
  const router = useRouter();
  const [open, setOpen] = useState(false);
  const [input, setInput] = useState('');
  const [busy, setBusy] = useState(false);
  const [choices, setChoices] = useState<Choices>();
  if (!canRegisterModel) return null;

  function select(card: Card) {
    setOpen(false);
    onCard(card);
  }

  async function preview(reference: string, selection?: { file: string } | { model_type: string }) {
    if (busy || !reference) return;
    setBusy(true);
    try {
      const result = await request.post<Draft | Choices>('/v1/models/huggingface/preview',
        { reference, ...selection }, { timeout: 40000 });
      if (result.kind === 'draft') {
        prepareDraft(result);
        setOpen(false);
        router.push('/register-model/' + result.model_type);
      } else if (result.kind === 'existing') {
        const unique = new Map(result.matches.map(card => [JSON.stringify([card.model_type, card.model_name, card.is_builtin]), card]));
        const matches = Array.from(unique.values());
        if (matches.length === 1) select(matches[0]);
        else setChoices({ kind: 'existing', matches });
      } else setChoices(result);
    } catch {
      // The shared HTTP interceptor reports server errors.
    } finally {
      setBusy(false);
    }
  }

  return (
    <Dialog open={open} onOpenChange={next => {
      if (busy) return;
      if (next) { setChoices(undefined); setInput(''); }
      setOpen(next);
    }}>
      <DialogTrigger asChild>
        <Button variant="outline">Hugging Face</Button>
      </DialogTrigger>
      <DialogContent showCloseButton={!busy} maskClosable={!busy}>
        <DialogHeader>
          <DialogTitle>{t('launchModel.hfPreview')}</DialogTitle>
          <DialogDescription>{t('launchModel.hfHelp')}</DialogDescription>
        </DialogHeader>
        <form className="flex gap-2" onSubmit={e => { e.preventDefault(); void preview(input.trim()); }}>
          <Input aria-label="Hugging Face" placeholder="https://huggingface.co/owner/repo" value={input}
            disabled={busy} onChange={e => {setInput(e.target.value); setChoices(undefined);}} />
          <Button type="submit" disabled={busy || !input.trim()}>{busy ? '…' : t('launchModel.hfPreview')}</Button>
        </form>
        {choices && <div className="grid gap-2 overflow-y-auto max-h-64">
          {choices.kind === 'existing' ? choices.matches.map(card => (
            <Button variant="outline" key={JSON.stringify(card)} onClick={() => select(card)}>
              {card.model_type} · {card.model_name} {!card.is_builtin && t('launchModel.hfCustom')}
            </Button>
          )) : <>
            {choices.text && ['LLM', 'embedding', 'rerank'].map(model_type => (
              <Button key={model_type} disabled={busy} variant="outline" onClick={() => preview(choices.reference, {model_type})}>{model_type}</Button>
            ))}
            {choices.files.map(file => (
              <Button key={file} disabled={busy} variant="outline" className="h-auto whitespace-normal break-all"
                onClick={() => preview(choices.reference, {file})}>{file}</Button>
            ))}
          </>}
        </div>}
      </DialogContent>
    </Dialog>
  );
}
