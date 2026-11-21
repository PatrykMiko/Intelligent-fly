"""Jednorazowa redukcja LR po utrzymanej jakości walidacji, z twardym budżetem."""
import copy
import math


class ValidationGate:
    def __init__(self, train, state=None):
        self.policy = copy.deepcopy(train['validation_gate'])
        p = self.policy
        required = {'threshold', 'consecutive', 'min_high_steps', 'max_high_steps', 'stabilization_steps', 'factor'}
        if not required <= set(p) or set(p) - required - {'reduce_at_limit'}:
            raise ValueError('Niepełna konfiguracja validation_gate')
        if not isinstance(p.get('reduce_at_limit', False), bool):
            raise ValueError('reduce_at_limit musi być wartością logiczną')
        if (not 0 <= p['threshold'] <= 1 or not 0 < p['factor'] < 1
                or not all(isinstance(p[k], int) and p[k] > 0 for k in
                           ('consecutive', 'min_high_steps', 'max_high_steps', 'stabilization_steps'))
                or p['min_high_steps'] > p['max_high_steps']
                or train['steps'] != p['max_high_steps'] + p['stabilization_steps']
                or any(p[k] % train['eval_every'] for k in
                       ('min_high_steps', 'max_high_steps', 'stabilization_steps'))):
            raise ValueError('Niepoprawny próg, budżet lub siatka validation_gate')
        self.state = copy.deepcopy(state) if state is not None else {
            'consecutive': 0, 'trigger_step': None, 'last_observation': 0,
            'end_step': p['max_high_steps']}
        if p.get('reduce_at_limit') and state is None:
            self.state['trigger_reason'] = None
        if p.get('reduce_at_limit') and 'trigger_reason' not in self.state:
            raise ValueError('Brak przyczyny redukcji w stanie harmonogramu')

    def observe(self, step, exact):
        if not math.isfinite(exact) or not 0 <= exact <= 1:
            raise ValueError('Niepoprawna walidacja dla validation_gate')
        if step <= self.state['last_observation']:
            raise ValueError('Powtórzona lub cofnięta walidacja')
        self.state['last_observation'] = step
        if self.state['trigger_step'] is not None or step > self.policy['max_high_steps']:
            return False
        if step < self.policy['min_high_steps']:
            self.state['consecutive'] = 0
            return False
        self.state['consecutive'] = self.state['consecutive'] + 1 if exact >= self.policy['threshold'] else 0
        quality = self.state['consecutive'] >= self.policy['consecutive']
        limit = self.policy.get('reduce_at_limit', False) and step == self.policy['max_high_steps']
        if quality or limit:
            self.state['trigger_step'] = step
            self.state['end_step'] = step + self.policy['stabilization_steps']
            if self.policy.get('reduce_at_limit'):
                self.state['trigger_reason'] = 'validation' if quality else 'budget_limit'
            return True
        return False

    def result(self, step):
        reached = (self.state.get('trigger_reason') == 'validation' if self.policy.get('reduce_at_limit')
                   else self.state['trigger_step'] is not None)
        return dict(self.state, threshold_reached=reached,
                    stabilization_complete=self.state['trigger_step'] is not None and step == self.state['end_step'])
