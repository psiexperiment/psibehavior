import logging
log = logging.getLogger(__name__)

from dataclasses import dataclass
import enum

import numpy as np


class TrialScore(enum.Enum):
    '''
    Defines the different types of scores for each trial in a behavioral
    experiment
    '''
    invalid = 0
    incorrect = 1
    correct = 2


@dataclass
class TrialOutcome:
    '''
    How the trial manager scored a response (see
    `BaseTrialManager.score_response`), and what the plugin does next.
    '''
    #: Passed to `trial_complete` (e.g., to decide whether to repeat the
    #: trial). The trial log gets its name if it is an enum member, otherwise
    #: the score itself. `trial_complete` can log something else.
    score: object

    #: The trial log's `correct` column.
    correct: bool

    #: True to reward the response (at the port the animal answered).
    reward: bool = False

    #: Length of the timeout that follows (s). 0 for none. It runs once the
    #: animal leaves the response port (or the nose-poke), and restarts if
    #: the animal returns to a response port during it.
    timeout: float = 0

    #: True to stop the stimulus at once (e.g., when the animal withdrew from
    #: the nose-poke early).
    stop_stim: bool = False

    #: True if a nose-poke response (`'np'`) also starts the nose-poke for
    #: the next trial, which is prepared at once, with no intertrial interval
    #: (e.g., a correct reject in psilbhb's go/nogo). The animal must still
    #: hold the nose-poke for `np_duration`, counted from the poke. Ignored
    #: for other responses and when there is a timeout.
    poke_starts_next_trial: bool = False


class BaseTrialManager:

    #: List of parameters to add to GUI. Eliminates the need for a custom
    #: `TrialManagerManifest` class if you only want to add new parameters to
    #: the GUI.
    default_parameters = []

    #: Default group name for each parameter in `default_parameters`. If None,
    #: `group_name`, must be provided for each parameter.
    default_group_name = None

    #: EpochWaveform instance used for managing waveform.
    waveform = None

    #: The `manager_kwargs` set on the `TrialManagerManifest` (set by
    #: `configure_trial_manager` after the manager is created).
    manager_kwargs = {}

    @classmethod
    def get_default_parameters(cls, **kwargs):
        '''
        Return the parameters to add to the GUI.

        `kwargs` are the `manager_kwargs` set on the `TrialManagerManifest`.
        Subclasses can override this to tailor the parameters to the paradigm
        definition. Unknown keyword arguments must be ignored. The result must
        be deterministic since the generated context items are cached per
        manifest.
        '''
        return cls.default_parameters

    #: Scores used by the default `score_response`.
    scores = TrialScore

    def __init__(self, controller, prefix='', *, N_response):
        '''
        `controller` provides the context, the clock (`get_ts`) and the
        outputs. `N_response` is the number of response ports (1 for go/nogo,
        2 or more for N-AFC).
        '''
        self.controller = controller
        self.context = controller.context
        self.prefix = prefix
        self.N_response = N_response
        self.trial_number = 0

        #: Conditions of the prepared (or current) trial: the ports scored as
        #: correct, the ports rewarded and the ports followed by a timeout.
        #: Port 0 is a nose-poke and -1 is no response. Used by the default
        #: `score_response` and `training_reward_port`.
        self.conditions = None

        #: Description of the prepared (or current) trial for the status bar.
        self.state_str = ''

        #: True if the prepared trial is the remind trial the user requested
        #: (see `prepare_trial`). The plugin clears the request once this
        #: trial starts.
        self.fulfills_remind_request = False

    def get_value(self, value_name, *args, **kw):
        '''
        Get value of parameter, applying prefix if needed
        '''
        return self.context.get_value(f'{self.prefix}{value_name}', *args, **kw)

    def training_reward_port(self):
        '''
        The port to reward when the response window opens in training mode,
        or None for no reward. The default is the rewarded port if there is
        exactly one.
        '''
        reward_condition = self.conditions[1]
        if len(reward_condition) == 1:
            return reward_condition[0]
        return None

    def prepare_trial(self, remind_requested=False):
        '''
        Prepare the next trial and set `conditions`, `state_str` and
        `fulfills_remind_request`.

        `remind_requested` is True if the user requested a remind trial that
        has not been presented yet. It stays True (and the trial may be
        prepared again) until a trial with `fulfills_remind_request` starts.

        Subclasses are responsible for setting 'trial_type' and 'trial_subtype'
        in the context, e.g.:

            self.context.set_value('trial_type', 'nogo')
            self.context.set_value('trial_subtype', 'repeat')

        Trial type will be specific to the paradigm and should be coded
        appropriately. Trial subtype indicates if it is a special class (e.g.,
        'repeat', 'forced', 'remind', 'warmup') that may need to be excluded
        from analysis.

        This may be called more than once before the trial is started (e.g.,
        when the user applies changes or requests a remind trial). Any state
        that tracks the trial sequence should be updated in `trial_complete`,
        not here.

        A subclass that overrides both `score_response` and
        `training_reward_port` need not set `conditions`.
        '''
        raise NotImplementedError

    def score_response(self, response, side):
        '''
        Score the animal's response to the trial in progress.

        Parameters
        ----------
        response : {'port', 'np', 'no_response', 'early_np'}
            What the animal did: answered at a response port, nose-poked again
            during the response window, did not respond before the response
            window closed, or withdrew from the nose-poke before the response
            window opened.
        side : int or None
            The port answered (numbered from 1) for 'port', 0 for 'np' and
            None otherwise.

        Returns
        -------
        outcome : TrialOutcome or None
            None to ignore the response (the trial goes on). Only a 'port' or
            'np' response can be ignored.

        The default scores by `conditions`. A nose-poke counts as port 0 and
        no response as port -1. No response is invalid unless -1 is a correct
        response, and an early withdrawal is always invalid. The stimulus
        stops on an invalid trial. An early withdrawal is followed by a
        timeout of `early_np_to_duration`.
        '''
        scores = self.scores
        response_condition, reward_condition, timeout_condition = \
            self.conditions
        if response == 'early_np':
            return TrialOutcome(
                scores.invalid, False,
                timeout=self.context.get_value('early_np_to_duration'),
                stop_stim=True)
        if response == 'no_response':
            if -1 in response_condition:
                # E.g., a nogo trial, where the animal is correct to withhold.
                return TrialOutcome(scores.correct, True)
            return TrialOutcome(scores.invalid, False, stop_stim=True)
        correct = side in response_condition
        if side in timeout_condition:
            timeout = self.context.get_value('to_duration')
        else:
            timeout = 0
        return TrialOutcome(
            scores.correct if correct else scores.incorrect,
            correct,
            reward=side in reward_condition,
            timeout=timeout,
        )

    def start_trial(self, delay):
        raise NotImplementedError

    def end_trial(self, delay):
        raise NotImplementedError

    def trial_complete(self, response, score, info):
        raise NotImplementedError


@dataclass
class PreparedTrial:
    '''
    A trial that has been prepared by `NAFCTrialManager.prepare_trial`.
    '''
    #: Stimulus (and trial type/subtype) that will be written to the context.
    stim: dict

    #: Waveform queued on the output for this trial.
    waveform: object

    #: Everything the plan depended on. If this is unchanged at the next
    #: `prepare_trial`, the trial is reused rather than re-planned.
    key: tuple

    #: Why this trial was chosen (e.g., 'n_remind', 'user_remind', 'warmup',
    #: 'forced', 'repeat', 'normal').
    source: str

    #: True once `start_trial` has been called.
    started: bool = False


class NAFCTrialManager(BaseTrialManager):

    default_parameters = [
        {
            'name': 'target_probability',
            'label': 'Target probability (frac.)',
            'compact_label': 'Pr',
            'default': 0.5,
            'scope': 'arbitrary',
            'group_name': 'trial_sequence',
        },
        {
            'name': 'max_reference',
            'label': 'Max. consec. ref. trials',
            'compact_label': 'Max. Ref.',
            'default': 5,
            'scope': 'arbitrary',
            'group_name': 'trial_sequence',
        },
        {
            'name': 'remind_trials',
            'label': 'Remind trials',
            'compact_label': 'N remind',
            'scope': 'experiment',
            'default': 10,
            'group_name': 'trial_sequence',
        },
        {
            'name': 'warmup_trials',
            'label': 'Warmup trials',
            'compact_label': 'N warmup',
            'scope': 'experiment',
            'default': 20,
            'group_name': 'trial_sequence',
        },
    ]

    def __init__(self, controller, prefix='', *, N_response):
        super().__init__(controller, prefix, N_response=N_response)
        self.prior_response = None
        self.prior_score = None
        self.rng = np.random.default_rng()
        self.consecutive_reference = 0
        self.trial_number = 0

        #: Stimulus of the most recently prepared trial. Kept for subclasses
        #: that read it; use `last_completed_stim` for the previous trial.
        self.current_stim = {}

        #: Stimulus of the most recently completed trial.
        self.last_completed_stim = None

        #: Trial that has been prepared but not started.
        self._pending = None

        #: Trial that has been started but not completed.
        self._played = None

    ############################################################################
    # Trial lifecycle
    ############################################################################
    def prepare_trial(self, remind_requested=False):
        '''
        Prepare the next trial, or reuse the prepared trial if nothing it
        depends on has changed.

        The trial sequence state (trial number, consecutive references,
        prior response) is only updated in `trial_complete`, so calling this
        repeatedly before the trial starts neither re-draws the stimulus nor
        double-counts anything.
        '''
        if self._played is not None:
            # The plugin never prepares while a trial is in progress. If it
            # did, planning would overwrite the context values (and status
            # line) and the conditions of the trial that is playing.
            log.error('Cannot prepare a trial while a trial is in progress')
            return

        remind_requested = bool(remind_requested)
        key = (self._snapshot(), remind_requested, self.trial_number)

        old = self._pending
        if old is not None and old.key == key:
            log.info('Reusing prepared trial')
            self._activate(old)
            return

        # Build the new trial before discarding the old one. If planning
        # fails (e.g., an invalid stimulus parameter), the old trial is left
        # intact and its key no longer matches, so the next prepare plans
        # again. Reverting the change then reuses the old trial, which must
        # therefore not have been cancelled.
        stim, source = self._plan(remind_requested)
        waveform = self.stim_waveform(stim)
        with self.output.engine.lock:
            waveform = self.output.add_waveform(waveform)
            if old is not None:
                log.info('Discarding prepared trial')
                old.waveform.cancel()
        pending = PreparedTrial(stim=stim, waveform=waveform, key=key,
                                source=source)
        self._pending = pending
        self.current_stim = stim
        self._activate(pending)

    def start_trial(self, delay):
        if self._played is not None:
            raise RuntimeError('Cannot start a trial while a trial is in '
                               'progress')
        pending = self._pending
        if pending is None:
            raise RuntimeError('No prepared trial to start')
        with self.output.engine.lock:
            ts = self.controller.get_ts()
            pending.waveform.start(ts + delay, allow_belated=True)
        pending.started = True
        self._played = pending
        self.waveform = pending.waveform
        return ts

    def end_trial(self, delay=0):
        if self._played is not None:
            with self.output.engine.lock:
                self._played.waveform.cancel()
        elif self._pending is not None:
            # Drop it as well, so that it cannot be reused.
            with self.output.engine.lock:
                self._pending.waveform.cancel()
            self._pending = None

    def trial_complete(self, response, score, info):
        played = self._played
        if played is None:
            # Should never happen. Keep the trial log columns consistent and
            # leave the trial sequence untouched.
            log.error('Trial completed without a started trial')
            info['stim_start'] = np.nan
            info['stim_complete'] = False
            return
        info['stim_start'] = played.waveform.actual_ts
        info['stim_complete'] = played.waveform.complete
        self.prior_response = response
        self.prior_score = score
        self.last_completed_stim = played.stim
        if played.stim['trial_type'] == 'reference':
            self.consecutive_reference += 1
        else:
            self.consecutive_reference = 0
        self.trial_number += 1
        if self._pending is played:
            self._pending = None
        self._played = None

    ############################################################################
    # Planning
    ############################################################################
    def _snapshot(self):
        '''
        Values of the parameters that the trial plan depends on.

        This covers the parameters owned by the trial manager (including the
        stimulus parameters defined by subclasses) plus `repeat_incorrect`. If
        any of these change (e.g., the user applies a change to the stimulus
        parameters), the prepared trial is discarded and re-planned.
        '''
        # Use the parameters actually added to the GUI, which may depend on
        # the manifest's `manager_kwargs`.
        parameters = type(self).get_default_parameters(**self.manager_kwargs)
        names = [f'{self.prefix}{p["name"]}' for p in parameters
                 if p.get('type', 'Parameter') != 'Result']
        names.append('repeat_incorrect')
        values = []
        for name in names:
            try:
                values.append(repr(self.context.get_value(name)))
            except Exception as e:
                values.append(f'<{type(e).__name__}>')
        return tuple(values)

    def _plan(self, remind_requested):
        '''
        Choose the next trial using only the state of completed trials.

        Returns
        -------
        stim : dict
            Stimulus returned by `next_stim` (or copied from the last completed
            trial for a repeat) with `trial_subtype` added.
        source : str
            Why this trial was chosen.
        '''
        repeat_mode = self.context.get_value('repeat_incorrect')
        target_probability = self.get_value('target_probability')
        n_remind = self.get_value('remind_trials')
        n_warmup = self.get_value('warmup_trials')
        max_reference = self.get_value('max_reference')
        correct = self.scores.correct

        if self.trial_number < n_remind:
            # String of consecutive easy target trials at beginning to get
            # animal warmed up.
            trial_subtype, source = 'remind', 'n_remind'
            stim = self.next_stim(remind=True, target_probability=1)
        elif remind_requested:
            # User has requested an easy target trial.
            trial_subtype, source = 'remind', 'user_remind'
            stim = self.next_stim(remind=True, target_probability=1)
        elif self.trial_number < (n_remind + n_warmup):
            # Now, continue providing easy trials, but alternate between target
            # and reference.
            trial_subtype, source = 'remind', 'warmup'
            stim = self.next_stim(remind=True, target_probability=target_probability)
        elif self.consecutive_reference > max_reference:
            # We have exceeded the maximum number of reference trials. Force a
            # target trial.
            trial_subtype, source = 'forced', 'forced'
            stim = self.next_stim(target_probability=1)
        elif self.prior_response is None or self.last_completed_stim is None:
            # No remind or warmup trials have been requested, and this is the
            # very first trial. Just go right into the task.
            trial_subtype, source = None, 'normal'
            stim = self.next_stim(target_probability=target_probability)
        elif repeat_mode == 1 and self.prior_response == 'early_np':
            # Repeat only trials where animal did not maintain nose poke long
            # enough (e.g., during the nose poke hold period).
            trial_subtype, source = 'repeat', 'repeat'
            stim = self.last_completed_stim
        elif repeat_mode == 2 and self.prior_score != correct:
            # Repeat all incorrect trials.
            trial_subtype, source = 'repeat', 'repeat'
            stim = self.last_completed_stim
        elif repeat_mode == 3 and self.prior_score != correct and \
                self.last_completed_stim['trial_type'] == 'reference':
            # Repeat only nogo trials where the animal false alarmed.
            trial_subtype, source = 'repeat', 'repeat'
            stim = self.last_completed_stim
        else:
            # This is not the first trial, it is outside the remind/warmup
            # window, and does not need to be repeated.
            trial_subtype, source = None, 'normal'
            stim = self.next_stim(target_probability=target_probability)

        stim = dict(stim)
        stim['trial_subtype'] = trial_subtype
        return stim, source

    def _activate(self, trial):
        # Always (re)write the stimulus to the context. Applying changes
        # clears values set in the context, so a reused trial must be written
        # again.
        self.context.set_values(trial.stim)
        self.conditions = self.get_conditions(trial.stim)
        self.state_str = self.get_trial_state_str(trial.stim)
        self.fulfills_remind_request = trial.source == 'user_remind'

    ############################################################################
    # Conditions
    ############################################################################
    def get_trial_state_str(self, stim):
        trial_info = f'Trial {self.trial_number+1}: {stim["trial_type"].capitalize()}'
        if stim['trial_subtype'] is not None:
            trial_info = f'{trial_info} ({stim["trial_subtype"]})'
        stim_info = self.get_stim_str(stim)
        return f'{trial_info}, {stim_info}'

    def get_conditions(self, stim):
        if self.N_response == 2:
            side = 1 if stim['trial_type'] == 'reference' else 2
            response_condition = [side]
            reward_condition = [side]
            timeout_condition = [1, 2]
            timeout_condition.remove(side)
        elif self.N_response == 1:
            if stim['trial_type'] == 'reference':
                response_condition = [-1, 0]
                reward_condition = []
                timeout_condition = [1]
            else:
                response_condition = [1]
                reward_condition = [1]
                timeout_condition = []

        if not self.deliver_reward(stim):
            # Override reward condition to not provide a reward if it's near
            # threshold.
            reward_condition = []
        return response_condition, reward_condition, timeout_condition

    ############################################################################
    # Methods subclasses must implement
    ############################################################################
    def next_stim(self, target_probability, remind=False):
        raise NotImplementedError

    def deliver_reward(self, stim):
        '''
        True if a correct response on this trial should be rewarded (e.g.,
        return False for targets near threshold).

        This is asked for reference trials too. With a response port for
        references (N_response > 1), return True for them to reward correct
        reference responses. With one port (go/nogo), there is nothing to
        reward on a reference trial whatever this returns.
        '''
        raise NotImplementedError

    def get_stim_str(self, stim):
        raise NotImplementedError

    def stim_waveform(self, stim):
        raise NotImplementedError
