'use client';

import { Moon } from 'lucide-react';

import { Input } from '@/components/ui/input';
import { Switch } from '@/components/ui/switch';
import { useI18n } from '@/contexts/i18n-context';

export interface IdleSleepFormState {
  enabled: boolean;
  idleUnloadMinutes: number;
  idleExitMinutes: number;
  restoreOnDemand: boolean;
}

export interface IdleSleepPayload {
  enabled: boolean;
  idle_unload_seconds: number;
  idle_exit_seconds: number;
  restore_on_demand: boolean;
}

export const DEFAULT_IDLE_SLEEP_STATE: IdleSleepFormState = {
  enabled: false,
  idleUnloadMinutes: 15,
  idleExitMinutes: 30,
  restoreOnDemand: true,
};

export function validateIdleSleepState(state: IdleSleepFormState): string | null {
  if (!state.enabled) return null;
  if (
    !Number.isFinite(state.idleUnloadMinutes) ||
    state.idleUnloadMinutes < 0 ||
    !Number.isFinite(state.idleExitMinutes) ||
    state.idleExitMinutes < 0
  ) {
    return 'launchModel.idleSleep.invalidTimeout';
  }
  if (
    state.idleUnloadMinutes > 0 &&
    state.idleExitMinutes > 0 &&
    state.idleExitMinutes < state.idleUnloadMinutes
  ) {
    return 'launchModel.idleSleep.exitBeforeUnload';
  }
  return null;
}

export function buildIdleSleepPayload(state: IdleSleepFormState): IdleSleepPayload | undefined {
  if (!state.enabled) return undefined;
  return {
    enabled: true,
    idle_unload_seconds: Math.max(0, Math.round(state.idleUnloadMinutes)) * 60,
    idle_exit_seconds: Math.max(0, Math.round(state.idleExitMinutes)) * 60,
    restore_on_demand: state.restoreOnDemand,
  };
}

interface IdleSleepConfigProps {
  value: IdleSleepFormState;
  disabled?: boolean;
  onChange: (next: IdleSleepFormState) => void;
}

export default function IdleSleepConfig({ value, disabled, onChange }: IdleSleepConfigProps) {
  const { t } = useI18n();
  const validationKey = validateIdleSleepState(value);

  const parseMinutes = (raw: string) => {
    const parsed = Number(raw);
    return Number.isFinite(parsed) && parsed >= 0 ? Math.floor(parsed) : 0;
  };

  return (
    <div className="col-span-2 rounded-md border border-border/80 bg-muted/20 p-3 space-y-3">
      <div className="flex items-center justify-between gap-3">
        <div className="flex items-center gap-2 text-sm font-medium">
          <Moon className="size-4 text-muted-foreground" />
          <span>{t('launchModel.idleSleep.title')}</span>
        </div>
        <label className="flex items-center gap-2 text-sm text-muted-foreground">
          <Switch
            checked={value.enabled}
            disabled={disabled}
            onChange={(enabled) => onChange({ ...value, enabled })}
          />
          <span>{t('launchModel.idleSleep.enableAutoWake')}</span>
        </label>
      </div>

      {value.enabled && (
        <div className="space-y-3 border-t border-border/60 pt-3">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <label className="space-y-1 text-xs text-muted-foreground">
              <span className="block font-medium text-foreground">
                {t('launchModel.idleSleep.idleUnloadMinutes')}
              </span>
              <div className="flex items-center gap-2">
                <Input
                  type="number"
                  min={0}
                  step={1}
                  disabled={disabled}
                  value={value.idleUnloadMinutes}
                  onChange={(e) =>
                    onChange({
                      ...value,
                      idleUnloadMinutes: parseMinutes(e.target.value),
                    })
                  }
                  aria-label={t('launchModel.idleSleep.idleUnloadMinutes')}
                />
                <span className="shrink-0 text-xs">{t('launchModel.idleSleep.minutesUnit')}</span>
              </div>
            </label>

            <label className="space-y-1 text-xs text-muted-foreground">
              <span className="block font-medium text-foreground">
                {t('launchModel.idleSleep.idleExitMinutes')}
              </span>
              <div className="flex items-center gap-2">
                <Input
                  type="number"
                  min={0}
                  step={1}
                  disabled={disabled}
                  value={value.idleExitMinutes}
                  onChange={(e) =>
                    onChange({
                      ...value,
                      idleExitMinutes: parseMinutes(e.target.value),
                    })
                  }
                  aria-label={t('launchModel.idleSleep.idleExitMinutes')}
                />
                <span className="shrink-0 text-xs">{t('launchModel.idleSleep.minutesUnit')}</span>
              </div>
            </label>
          </div>

          <label className="flex items-center gap-2 text-xs text-muted-foreground">
            <Switch
              checked={value.restoreOnDemand}
              disabled={disabled}
              onChange={(restoreOnDemand) => onChange({ ...value, restoreOnDemand })}
            />
            <span>{t('launchModel.idleSleep.restoreOnDemand')}</span>
          </label>

          {validationKey && <p className="text-xs text-destructive">{t(validationKey)}</p>}
        </div>
      )}
    </div>
  );
}
