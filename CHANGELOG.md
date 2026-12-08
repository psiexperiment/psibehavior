# Changelog

Changes to what the paradigms do (what the animal gets, what is played, what
is saved), so that data from before and after a change can be told apart, and
changes to the API that paradigms built on psibehavior (e.g., abts, psilbhb)
use. Other code-only changes are not listed.

## Unreleased

### Behavior

- **Timeout after an early nose-poke withdrawal.** The new *Early NP timeout
  duration* (`early_np_to_duration`) sets the length of a timeout after the
  animal withdraws from the nose-poke during the hold period (`early_np`). It
  defaults to 0 (no timeout), so sessions that do not set it run as before.
- **A trial's timeout is the length in effect for the trial.** When Apply was
  clicked during a trial, the changes are applied once the trial ends, after
  its result is logged. The timeout after that trial used the new
  `to_duration`, while the trial log recorded the old one. It now uses the
  length recorded with the trial, including when it restarts because the
  animal returned to a response port.

- **A reward that no dispenser answers is an error.** psi ignores an event
  that nothing answers, so a reward asked for with a port numbered wrongly
  (e.g., True rather than 1), or with no dispenser for the port, meant the
  animal was silently not rewarded. The controller now raises an error.

### Event log

- **Every state logs its start and end.** A state that lasts 0 s (e.g., a
  hold duration of 0, or an intertrial interval of 0) logged neither, so the
  event log had no `hold_start` and `hold_duration_elapsed` rows (or
  `iti_start` and `iti_duration_elapsed` rows). They are now logged, at the
  same time.
- **`to_start` has a timestamp.** The event log's `to_start` row had no
  timestamp. It now has the time the trial ended, when the timeout begins
  (it runs once the animal leaves the response port or nose-poke).
- **`response_end` is logged once when the animal does not respond.** It was
  logged twice when the response window ended without a response.

### API

- **The timeout light is always included.** `timeout.Light` is a required
  plugin, as the reward dispensers are, so a paradigm that lists it no
  longer has to pass `'required': True`. Its toggle is labeled "Room light"
  in the Equipment menu.
- **`BehaviorPlugin.reward_event(port)`** names the event that rewards a
  port (`deliver_reward_<port>`), **`deliver_reward(port, timestamp)`**
  gives the reward (raising an error if no dispenser answers).
- **`BaseRewardDispenser.channel_name`**: the software-timed digital output
  channel that triggers the dispenser, if it differs from `output_name`
  (e.g., two dispensers' outputs on one valve).
- **`BehaviorManifest` settings for paradigms with other hardware or data
  layouts** (e.g., psilbhb). Their defaults keep what was saved and shown:
  - `context_defaults`: defaults of the settings;
  - `continuous_output_type`: 'callback' (fed by the stim managers) or
    'source' (a ContinuousOutput whose source the paradigm sets);
  - `behavior_inputs`: the IR sensor inputs saved;
  - `loopback_names`: the speaker loopback (or monitor) inputs plotted;
  - `soundcard_inputs`: the inputs saved in `soundcard_data` (none: no
    store). It defaults to every loopback plus the microphones. That was
    `loopback_1` plus the microphones, the same for every paradigm with one
    output; a paradigm with more outputs and loopbacks now saves them all.
    It follows `microphone_names` when a paradigm sets them after the IO
    is loaded;
  - `ir_y_max` and `loopback_y_max`: the plot ranges.

- **The trial manager scores responses.** `BaseTrialManager.score_response`
  returns a `TrialOutcome` (score, whether it is correct, whether it is
  rewarded, the timeout length and whether the stimulus stops), or None to
  ignore the response. The default scores as the plugin did.
- **The trial manager keeps the trial's conditions.** `prepare_trial` sets
  `conditions` instead of returning them, and the plugin no longer has
  `response_condition`, `reward_condition` or `timeout_condition`. In
  training mode, the plugin rewards the port `training_reward_port` gives.
- **`NAFCTrialScore` is now `TrialScore`**, imported from
  `psibehavior.paradigms.api`. It is the trial manager's `scores`; the plugin
  no longer has `scores`. Trial logs are unchanged (they record the score's
  name, e.g., `correct`).
- **Trial managers are created with `N_response`** (a required keyword
  argument), rather than reading it from the plugin.
- **Remind requests and the status line go through the plugin.** The plugin
  passes the remind request to `prepare_trial(remind_requested=...)` and
  clears it once a trial with `fulfills_remind_request` starts. The trial
  manager sets `state_str` rather than the plugin's `trial_state_str`.
- **A nose-poke response can start the next trial.** When the trial
  manager's `TrialOutcome` sets `poke_starts_next_trial` for a nose-poke
  response (`np`), the next trial is prepared at once, without an
  intertrial interval. The animal still has to hold that poke for
  `np_duration`, counted from when it poked. It defaults to False (go to the
  intertrial interval, as before). psilbhb's go/nogo uses it for a correct
  reject.
- **The response port event names can be changed** with
  `response_event_prefix` (on `BehaviorPlugin` and `BehaviorManifest`). The
  default, `resp` (e.g., `resp_1_start`), is unchanged.
