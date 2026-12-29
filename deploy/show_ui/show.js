/*
 * Copyright (c) 2026, kemjensak.
 * All rights reserved.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

/*
 * The page of a dance show: the robots, the buttons of the show and the music.
 *
 * The page keeps no state of the show. Everything it shows comes from the console's event stream
 * (/api/events), and every button sends one request to the console, which decides. What the page owns is the
 * music: it decodes the song, and at GO it starts it on the audio device's clock so that the sound is heard at the
 * instant the console named.
 *
 * Three clocks meet here, and the page converts between them:
 *   console clock [s]      the clock the start time T0 is on (the console's /api/time)
 *   page clock [ms]        performance.now()
 *   audio clock [s]        AudioContext.currentTime, the clock AudioBufferSourceNode.start() is on
 * console <-> page comes from several /api/time exchanges, of which the one with the shortest round trip counts.
 * page <-> audio comes from AudioContext.getOutputTimestamp(), which pairs an audio time with the page time at which
 * that sample leaves the audio device; the latency values the browser reports are shown and logged, never added.
 * A Firefox is not asked (see asksOutput): there the page pairs the audio clock and the page clock itself.
 *
 * No library, no build step and no address outside this PC: the venue may have no internet.
 */

"use strict";

(() => {
  // ---------------------------------------------------------------- constants

  const HOLD_MS = 1000;
  /* How long Prepare, Arm and GO must be held [ms]. */
  const TOKEN_HEADER = "X-Show-Token";
  const CLIENT_HEADER = "X-Show-Client";
  const STREAM_SILENCE_MS = 1500;
  /* The console sends a state at least every 250 ms; after this long without one the page shows "no connection". */
  const STREAM_RETRY_MS = 1000;
  /* A page without a stream asks for one again this often [ms]. */
  const STREAM_RETRY_FAST_MS = 250;
  const STREAM_RETRY_FAST_FOR_MS = 1500;
  /* Right after a stream was refused or lost the page asks faster, for this long [ms]: a page that was loaded
     again while as many pages are open as the console lets in is refused until the console has noticed that the
     old page is gone, and the robots get no heartbeat while it waits. */
  const TIMER_STEP_PROBE_MS = 80;
  /* Longest time the page watches performance.now() at its start to find the step in which it moves [ms]. */
  const TIMER_STEPS_SEEN = 4;
  const CARRIED_PART = 0.25;
  /* Output timestamps that carry less than this part of the output latency the browser reports are taken to
     carry none of it. */
  const LATENCY_WORTH_A_NOTE = 0.003;
  /* A reported output latency below this is not worth a note [s]. */
  const CLOCK_EXCHANGES = 8;
  /* Exchanges with /api/time in one measurement of the console's clock. */
  const CLOCK_REFRESH_MS = 10000;
  const CLOCK_RETRY_MS = 1000;
  /* How often the console's clock is measured again while the last measurement is too poor to arm with [ms]. */
  const CLOCK_MAX_AGE_MS = 60000;
  /* Oldest clock measurement a song may be scheduled with when a fresh one fails [ms]. */
  const OUTPUT_READ_GAP_MS = [60, 110];
  /* Shortest and longest time between two reads of the audio output's clock [ms]. The gap is drawn anew each time:
     the reads must not fall into step with the audio blocks, or all of them would meet the same part of a block. */
  const OUTPUT_READS_KEPT = 40;
  const OUTPUT_READ_MAX_AGE_MS = 3000;
  const OUTPUT_READS_NEEDED = 3;
  /* Reads of getOutputTimestamp() that the mapping from page time to audio time needs; with fewer the page falls
     back to currentTime and the reported latencies. */
  const MIN_SCHEDULE_AHEAD = 0.5;
  /* A song is only scheduled when its start is at least this far ahead on the audio clock [s]. */
  const TIMESTAMP_LOG_PERIOD_MS = 1000;
  const AUDIO_LOG_BATCH = 200;
  const CLICK_PERIOD_MS = 1000;
  const CLICK_PLAN_AHEAD_MS = 700;
  const CLICK_MIN_AHEAD_MS = 100;
  const FLASH_MS = 90;
  const STOP_REQUEST_TIMEOUT_MS = 5000;
  const ALIVE_PERIOD_MS = 500;
  /* The page that controls the show tells the console this often that it lives [ms]. The console takes a
     controlling page for closed that gave no sign for its limit (state.page.silence_limit, six of these
     periods). */
  const ALIVE_TIMEOUT_MS = 2000;
  /* A sign of life that got no answer in this time is given up, so that the next one can go [ms]. */
  const LANGUAGE_KEY = "rby1-show-language";
  const PAGE_KEY = "rby1-show-page";
  /* sessionStorage: the id of the page load of this tab that the console let in last. */
  const STORAGE_PROBE_KEY = "rby1-show-probe";
  const PAGE_ID = /^[0-9a-f]{24}$/;
  const IDLE_STATES = ["SETUP", "READY", "FINISHED"];
  const FREE_AGENT_STATES = ["IDLE", "DONE"];

  // ---------------------------------------------------------------- strings

  const STRINGS = {
    en: {
      "title": "RB-Y1 dance show",
      "connection.connecting": "connecting ...",
      "connection.connected": "connected to the console",
      "connection.lost": "NO CONNECTION TO THE CONSOLE",
      "connection.token": "the console refuses this page's token",
      "connection.pages": "too many pages open",
      "connection.alert": "NO DATA FROM THE CONSOLE since {time}. Everything below is the last state that arrived,"
        + " not the present one. The robots may have stopped by themselves; if one still moves, use its emergency"
        + " stop. STOP ALL is still sent when you press it.",
      "clock.page": "page clock ±{uncertainty}",
      "clock.unknown": "page clock not measured",
      "page.controller": "this page controls the show",
      "page.watcher": "another page controls the show: this one can watch and stop",
      "page.nobody": "no page controls the show",
      "stop.button": "STOP ALL",
      "stop.keys": "Space or Esc",
      "stop.note": "This web STOP is not an emergency stop: it needs this PC, the network and the robot's user PC."
        + " Keep the robot's emergency stop in your hand.",
      "stop.sending": "STOP sent to the console ...",
      "stop.answer": "STOP sent at {time}:",
      "stop.robot.stopped": "{robot}: stop delivered",
      "stop.robot.pending": "{robot}: NO ANSWER YET",
      "stop.robot.unconfirmed": "{robot}: THE STOP IS NOT CONFIRMED",
      "stop.unreached": "The stop is not confirmed for every robot. Use the robot's emergency stop if it still"
        + " moves. The console sends the stop again; the robot's card shows when it is confirmed.",
      "stop.failed": "THE STOP DID NOT REACH THE CONSOLE ({error}). Use the robot's emergency stop.",
      "stop.dismiss": "OK",
      "fatal.token": "This address has no token. Open the page with the full address the console printed"
        + " (http://127.0.0.1:.../?token=...).",
      "fatal.refused": "The console refuses this page's token. Open the page with the address the running console"
        + " printed.",
      "fatal.browser": "This browser has no Web Audio; the music cannot be played here.",
      "fatal.pages": "Too many pages of this show are open: the console lets in {limit}, and this one gets no data."
        + " Close another page of the show; this page asks again by itself. STOP ALL works from here.",
      "banner.dry_run": "Dry run: these robots will not move: {robots}.",
      "banner.link_loss_continue": "These robots dance on when the console cannot reach them, and a web STOP cannot"
        + " reach them then: {robots}.",
      "banner.clock_uncertainty": "Clock offset above the gate of {gate}: {robots}.",
      "banner.not_calibrated": "The sound delay of this venue is not calibrated.",
      "banner.robot_stopped": "Out of the show; the others go on: {robots}.",
      "banner.watcher": "Another page controls the show. This page plays no music and can only watch and stop.",
      "banner.detached": "No page controls the show: the console sends the robots no heartbeat. Reload this page"
        + " to take control.",
      "banner.no_tab_storage": "This browser stores nothing for this tab (its session storage is off or full), so"
        + " the console takes a reload of this page for a new page. Do not reload this page during a show: an armed"
        + " show is disarmed, and a running show gets no heartbeat and its robots stop.",
      "banner.silenced": "This page stood still for more than {limit} s (noticed at {time}): the browser froze or"
        + " slept, or it slowed the timers of this tab while the tab was hidden. The console took the page for"
        + " closed and sent the robots no heartbeat from then on: an armed show is disarmed by that, and a dancing"
        + " robot acts on its link-loss rule (it stops, unless its agent was started with --on-link-loss continue)."
        + " Keep this tab open and in front during a show.",
      "banner.stop_unconfirmed": "THE STOP IS NOT CONFIRMED for {robots}. Use the robot's emergency stop if it still"
        + " moves. The console sends the stop again until the agent answers, and sends these robots no heartbeat"
        + " until then: a robot whose agent was not started with --on-link-loss continue stops by itself.",
      "banner.stop_reopened": "THE STOP IS OPEN AGAIN for {robots}: the agent answered the stop but still reports"
        + " the dance process that was to end (answered but still dancing). Use the robot's emergency stop if it"
        + " still moves. The console sends the stop again until the agent reports that process gone (a further"
        + " answer to the stop does not close it), and sends these robots no heartbeat until then. Do not wait"
        + " for the robot to stop by itself: the agent's stop has not ended the process so far.",
      "banner.many_pages": "{pages} pages of this show are open and the console lets in no more than {limit}. A"
        + " browser has six connections for all of them together and every page holds one: close the pages you do"
        + " not need, so that STOP ALL always finds a free connection.",
      "banner.venue_error": "The stored sound delay of this venue cannot be used: {text}",
      "banner.durations_differ": "The motions of the robots are not equally long: {details}.",
      "banner.venue_dirty": "The sound delay values in the fields are not saved; a show uses the stored ones.",
      "audio.title": "Music",
      "audio.enable": "Enable audio",
      "audio.enable_again": "Enable audio again",
      "audio.stop_music": "Stop the music",
      "audio.file": "{file}, song position {position} at the start of the motion",
      "audio.loading": "loading the song ...",
      "audio.decoding": "decoding the song ...",
      "audio.error": "The song cannot be played: {error}",
      "audio.decoded": "Song decoded ({duration}, {rate} Hz, {channels} ch). Press Enable audio.",
      "audio.enabled": "Audio enabled. Song decoded ({duration}, {rate} Hz, {channels} ch).",
      "audio.scheduled": "Music scheduled: it starts in {seconds} s.",
      "audio.playing": "Music playing: {position} of {duration}.",
      "audio.ended": "The song is over.",
      "audio.stopped": "Music stopped.",
      "audio.numbers": "audio clock {rate} Hz, base latency {base}, output latency {output} (shown, not used);"
        + " mapping: {mapping}",
      "audio.mapping.output_timestamp": "output timestamps, spread {spread}",
      "audio.mapping.clocks": "audio clock against page clock, spread {spread}",
      "audio.mapping.fallback": "FALLBACK (no output timestamps): current time minus the reported latencies",
      "audio.mapping.none": "not measured yet",
      "audio.latency_note": "This browser's timestamps do not include the delay of the sound device ({output}"
        + " reported): calibrate the venue with this browser and this sound device.",
      "audio.latency_note.clocks": "This page does not ask this browser for its output timestamps or for the delay"
        + " of its sound device: the question can freeze a Firefox page. The music is timed by the audio clock alone"
        + " and leaves the sound device late by that delay unless the venue is calibrated with this browser and"
        + " this sound device.",
      "audio.join": "The show is under way and this page plays no music yet: press Enable audio to join the song.",
      "audio.re_enable.device": "The sound devices of this PC changed. Check the output and press Enable audio again.",
      "audio.re_enable.state": "The audio output is {state}. Press Enable audio again.",
      "audio.re_enable.show": "The sound output changed during the show. The music may be silent or late.",
      "audio.schedule_failed": "THE MUSIC WAS NOT SCHEDULED: {error} The console stops every robot before the start.",
      "audio.error.not_ready": "audio is not enabled.",
      "audio.error.clock": "the console's clock could not be measured.",
      "audio.error.late": "the start is only {ahead} s ahead on the audio clock.",
      "audio.error.over": "the song is shorter than the position it should start at.",
      "audio.error.console": "the console did not take the confirmation ({error}).",
      "audio.need": "Music: {reason}",
      "audio.need.loading": "the song is not decoded yet",
      "audio.need.enable": "press Enable audio",
      "audio.need.clock": "this page knows the console's clock only to ±{uncertainty} (round trip {rtt}, this"
        + " browser's clock moves in steps of {step}), which is above the gate of {gate}; a browser that hides its"
        + " clock cannot keep the music in time: use a normal browser profile",
      "audio.need.clock_unknown": "this page has not measured the console's clock yet",
      "venue.title": "Sound delay of this venue",
      "venue.trim": "Output trim [ms]",
      "venue.bias": "Late bias [ms]",
      "venue.device": "Sound device (note)",
      "venue.help": "Output trim: how long the sound takes from this PC to the ear (sound card, cable or radio,"
        + " amplifier, air). The music is sent that much earlier. Late bias: how much later than the motion the"
        + " music may be heard; it applies to the show only, not to the calibration click.",
      "venue.save": "Save as typed",
      "venue.save_calibrated": "Save as calibrated",
      "venue.revert": "Take the stored values back",
      "venue.stored": "Stored: output trim {trim}, late bias {bias}; calibrated {when}{device}.",
      "venue.stored_uncalibrated": "Stored: output trim {trim}, late bias {bias}; NOT CALIBRATED.",
      "venue.saved": "Saved.",
      "venue.invalid": "Output trim and late bias must be numbers between −1000 and 1000 ms.",
      "calibration.start": "Start the click",
      "calibration.stop": "Stop the click",
      "calibration.flash": "FLASH",
      "calibration.help": "A click sounds every second and this field flashes at the instant the click is meant to"
        + " be heard. Listen where the audience stands and change the output trim until click and flash come"
        + " together; then save as calibrated. The click is sent earlier by the output trim alone: the late bias is"
        + " not in it and applies to the show only. The flash itself is late by the screen's own delay (one to"
        + " three frames).",
      "calibration.status": "click {count}; sent {trim} before the beat (the output trim; the late bias is not in"
        + " the click); mapping: {mapping}",
      "calibration.need_audio": "Press Enable audio first.",
      "robots.title": "Robots",
      "robot.hardware": "Hardware",
      "robot.bundle": "Bundle",
      "robot.run": "Run",
      "robot.clock": "Clock",
      "robot.link": "Link",
      "robot.result": "Last result",
      "robot.hardware.value": "{reported} (expected: {expected})",
      "robot.hardware.any": "any",
      "robot.bundle.value": "{bundle}, sha256 {sha}",
      "robot.run.value": "{mode}, speed ×{speed}, stage ±{x} × ±{y} m, motion {duration} s from {start} s",
      "robot.run.dry": "DRY RUN (no motion)",
      "robot.clock.value": "offset {offset} s ± {uncertainty}, round trip {rtt}, measured {age} s ago",
      "robot.clock.none": "not measured yet (measured at Arm and at GO)",
      "robot.link.value": "answered {age} s ago; agent heard the console {heartbeat} s ago",
      "robot.link.none": "no answer",
      "robot.link.stale": "no data from the console",
      "robot.result.none": "none",
      "robot.result.value": "{outcome}{reason}; start delay {step0}, first command sent {first} after the start"
        + " time, largest slip {slip}, end displacement {displacement}",
      "robot.result.health": "hottest joint {joint} {temperature} °C; battery {low}–{high} V",
      "robot.result.warning": "WARNING: {text}",
      "robot.not_restored": "parameters not restored: {list}",
      "robot.ready": "ready for the show",
      "robot.offline": "no answer from its agent",
      "robot.refuses": "refuses this console",
      "robot.state.hint.IDLE": "not prepared",
      "robot.state.hint.DONE": "not prepared (last run is over)",
      "robot.state.hint.CHECKING": "check running",
      "robot.state.hint.PREPARING": "preparing: moving to the start posture",
      "robot.state.hint.READY": "waits for its start",
      "robot.ready_remaining": "{seconds} s left to start",
      "robot.state.hint.ARMED": "armed",
      "robot.state.hint.COUNTDOWN": "holds its start time",
      "robot.state.hint.DANCING": "dancing",
      "robot.question": "The dance process asks: “{text}”",
      "robot.tick.view": "I can see this robot and the area is clear",
      "robot.tick.mark": "The robot is on its floor mark",
      "robot.check": "Check",
      "robot.prepare": "Prepare",
      "robot.cancel": "Call the start off",
      "robot.stuck": "its dance process did not end after a stop",
      "robot.stop.pending": "STOP SENT, NO ANSWER YET ({attempts} sent in {seconds} s). The console sends it again.",
      "robot.stop.unconfirmed": "THE STOP OF THIS ROBOT IS NOT CONFIRMED ({attempts} sent in {seconds} s): {detail}."
        + " Use the emergency stop if the robot still moves. The console sends the stop again until its agent"
        + " answers, and sends this robot no heartbeat until then.",
      "robot.stop.reopened": "THE STOP OF THIS ROBOT IS OPEN AGAIN ({attempts} sent in {seconds} s): {detail}. Use"
        + " the emergency stop if the robot still moves. The console sends the stop again until its agent reports"
        + " that dance process gone (a further answer to the stop does not close it), and sends this robot no"
        + " heartbeat until then.",
      "stale.value": "last known: {text}",
      "hold.hint": "press and hold 1 s",
      "show.title": "Show",
      "show.state": "State",
      "show.arm": "ARM",
      "show.disarm": "Disarm",
      "show.go": "GO",
      "show.hint.SETUP": "Prepare every robot.",
      "show.hint.READY": "Every robot is ready. Hold ARM, then GO.",
      "show.hint.ARMED": "Armed: GO starts the countdown of {lead} s. The arm expires in {seconds} s.",
      "show.hint.COUNTDOWN": "Countdown.",
      "show.hint.RUNNING": "The show runs.",
      "show.hint.FINISHED": "The show is over: {outcome}.",
      "show.hint.FINISHED.none": "The show is over.",
      "show.robot_not_ready": "{robot}: {reason}",
      "show.clock.before": "until the start",
      "show.clock.after": "since the start",
      "show.clock.idle": "no start time",
      "show.clock.stale": "STALE: the time when the console was last heard",
      "show.problems.more": "▼ more below: scroll this list",
      "show.last_stop": "Last stop {seconds} s ago ({cause}{text}): {robots}",
      "show.stop.stopped": "{robot} stopped",
      "show.stop.pending": "{robot} NO ANSWER YET",
      "show.stop.unconfirmed": "{robot} NOT CONFIRMED ({attempts} sent: {detail})",
      "result.title": "Last show",
      "result.robot": "Robot",
      "result.outcome": "Outcome",
      "result.step0": "Start delay (step 0)",
      "result.first_command": "First command sent (after the start time)",
      "result.slip": "Largest schedule slip",
      "result.drift": "Clock drift",
      "result.displacement": "End displacement",
      "result.summary": "Outcome: {outcome}",
      "result.partial": " (results still arriving)",
      "result.lost": "no answer",
      "result.audio": "Music: self-check of the schedule {target} against its target ({t0} against the start"
        + " time); this figure only shows a song that joined late, not the delay of the browser or of the sound"
        + " device. Audio clock drift {drift} over {span} s ({pairs} timestamps).",
      "result.audio.carried": "The output timestamps carried {carried} of the {output} output latency the browser"
        + " reported.",
      "result.audio.unknown": "The output latency of the browser is not known to the page: the music left the"
        + " sound device late by it unless the venue's output trim holds it.",
      "result.audio.none": "Music: the page reported no schedule.",
      "result.log": "Show log: {path}",
      "result.log_error": "The show log could not be written: {error}",
      "log.title": "Console log",
      "command.failed": "{error}",
      "command.unreachable": "The console did not answer ({error}).",
      "console.not_this_robot": "this console cannot command or stop this robot: name mismatch or another key file"
        + " (the robot's name in the preset must be the --name of its agent, and both must hold the same key file);"
        + " until that is put right only the emergency stop stops this robot",
      "console.stop_not_confirmed": "its stop is not confirmed: the console sends the stop again until its agent"
        + " answers or reports no dance process, and sends the robot no heartbeat until then",
      "console.stop_open_again": "its stop is open again: its agent answered the stop but still reports the dance"
        + " process that was to end (answered but still dancing); the console sends the stop again until the agent"
        + " reports that process gone, and sends the robot no heartbeat until then",
      "console.unsigned_refusal": "HTTP status {status}, not signed by the agent (the answer came from a device on"
        + " the network, or from an agent that could not read or check the request)",
      "console.protocol_mismatch": "the agent speaks protocol {agent} and this console protocol {console}: update"
        + " both to the same version of the show software; until then this console does not arm this robot",
      "console.not_this_robot.short": "this console cannot command or stop this robot: name mismatch or another"
        + " key file (see the robot's card)",
      "console.stop_not_confirmed.short": "its stop is not confirmed (see the robot's card)",
      "console.stop_open_again.short": "its stop is open again: answered but still dancing (see the robot's card)",
      "console.no_answer": "no answer; the command may still be carried out within {seconds} s: watch the robot",
      "console.other_name": "the agent at {address} calls itself {reported}, not {expected}",
      "unsaved": "A show is armed or running. Closing this page ends the heartbeats and the robots stop.",
      "none": "–",
    },
    ko: {
      "title": "RB-Y1 댄스 쇼",
      "connection.connecting": "연결 중 ...",
      "connection.connected": "콘솔에 연결됨",
      "connection.lost": "콘솔과 연결 끊김",
      "connection.token": "콘솔이 이 페이지의 토큰을 거부함",
      "connection.pages": "열린 페이지가 너무 많음",
      "connection.alert": "{time} 이후 콘솔에서 데이터가 오지 않습니다. 아래 내용은 마지막으로 받은 상태이며 현재 상태가"
        + " 아닙니다. 로봇이 스스로 정지했을 수 있습니다. 로봇이 계속 움직이면 비상 정지 스위치를 누르십시오. 전체 정지를"
        + " 누르면 정지 명령은 그대로 전송됩니다.",
      "clock.page": "페이지 시계 ±{uncertainty}",
      "clock.unknown": "페이지 시계 미측정",
      "page.controller": "이 페이지가 쇼를 제어함",
      "page.watcher": "다른 페이지가 쇼를 제어 중: 이 페이지는 보기와 정지만 가능",
      "page.nobody": "쇼를 제어하는 페이지 없음",
      "stop.button": "전체 정지",
      "stop.keys": "Space 또는 Esc",
      "stop.note": "이 웹 정지는 비상 정지가 아닙니다. 이 PC, 네트워크, 로봇의 사용자 PC가 모두 동작해야 합니다."
        + " 로봇의 비상 정지 스위치를 손에 들고 계십시오.",
      "stop.sending": "콘솔에 정지 명령 전송 중 ...",
      "stop.answer": "{time} 정지 명령 전송:",
      "stop.robot.stopped": "{robot}: 정지 전달됨",
      "stop.robot.pending": "{robot}: 아직 응답 없음",
      "stop.robot.unconfirmed": "{robot}: 정지가 확인되지 않음",
      "stop.unreached": "모든 로봇의 정지가 확인되지는 않았습니다. 로봇이 계속 움직이면 비상 정지 스위치를 누르십시오."
        + " 콘솔이 정지 명령을 다시 보내며, 확인되면 로봇 카드에 표시됩니다.",
      "stop.failed": "정지 명령이 콘솔에 전달되지 않았습니다 ({error}). 로봇의 비상 정지 스위치를 누르십시오.",
      "stop.dismiss": "확인",
      "fatal.token": "주소에 토큰이 없습니다. 콘솔이 출력한 전체 주소(http://127.0.0.1:.../?token=...)로 여십시오.",
      "fatal.refused": "콘솔이 이 페이지의 토큰을 거부합니다. 실행 중인 콘솔이 출력한 주소로 여십시오.",
      "fatal.browser": "이 브라우저는 Web Audio를 지원하지 않아 음악을 재생할 수 없습니다.",
      "fatal.pages": "이 쇼의 페이지가 너무 많이 열려 있습니다. 콘솔은 {limit}개까지만 받으며 이 페이지는 데이터를 받지"
        + " 못합니다. 다른 쇼 페이지를 닫으십시오. 이 페이지가 자동으로 다시 요청합니다. 전체 정지는 이 페이지에서도"
        + " 동작합니다.",
      "banner.dry_run": "드라이런: 다음 로봇은 움직이지 않습니다: {robots}.",
      "banner.link_loss_continue": "다음 로봇은 콘솔과 연결이 끊겨도 계속 춤추며, 그때는 웹 정지가 전달되지 않습니다:"
        + " {robots}.",
      "banner.clock_uncertainty": "시계 오프셋 불확도가 기준 {gate}을(를) 넘음: {robots}.",
      "banner.not_calibrated": "이 공연장의 음향 지연이 보정되지 않았습니다.",
      "banner.robot_stopped": "쇼에서 빠짐(나머지는 계속): {robots}.",
      "banner.watcher": "다른 페이지가 쇼를 제어합니다. 이 페이지는 음악을 재생하지 않으며 보기와 정지만 할 수 있습니다.",
      "banner.detached": "쇼를 제어하는 페이지가 없습니다. 콘솔이 로봇에 하트비트를 보내지 않습니다. 제어하려면 이"
        + " 페이지를 새로 고치십시오.",
      "banner.no_tab_storage": "이 브라우저는 이 탭에 아무것도 저장하지 않습니다(세션 저장소가 꺼져 있거나 가득 참)."
        + " 그래서 이 페이지를 새로 고치면 콘솔은 새 페이지로 봅니다. 쇼 중에는 이 페이지를 새로 고치지 마십시오."
        + " ARM 상태의 쇼는 ARM이 해제되고, 진행 중인 쇼는 하트비트가 끊겨 로봇이 정지합니다.",
      "banner.silenced": "이 페이지가 {limit} s 넘게 멈춰 있었습니다({time}에 확인). 브라우저가 멈췄거나 절전 상태였거나,"
        + " 탭이 가려진 동안 브라우저가 이 탭의 타이머를 늦춘 경우입니다. 콘솔은 이 페이지가 닫힌 것으로 보고 그때부터"
        + " 로봇에 하트비트를 보내지 않았습니다. 그러면 ARM 상태의 쇼는 ARM이 해제되고, 춤추던 로봇은 연결 끊김 규칙에"
        + " 따릅니다(--on-link-loss continue 없이 시작한 에이전트의 로봇은 정지). 쇼 중에는 이 탭을 열어 두고 맨 앞에"
        + " 두십시오.",
      "banner.stop_unconfirmed": "다음 로봇의 정지가 확인되지 않았습니다: {robots}. 로봇이 계속 움직이면 비상 정지"
        + " 스위치를 누르십시오. 콘솔은 에이전트가 응답할 때까지 정지 명령을 다시 보내며, 그때까지 해당 로봇에 하트비트를"
        + " 보내지 않습니다. --on-link-loss continue 없이 시작한 에이전트의 로봇은 스스로 정지합니다.",
      "banner.stop_reopened": "다음 로봇의 정지가 다시 열렸습니다: {robots}. 에이전트가 정지에 응답했지만 끝났어야 할 댄스"
        + " 프로세스를 여전히 보고합니다(응답했으나 계속 춤추는 중). 로봇이 계속 움직이면 비상 정지 스위치를 누르십시오."
        + " 콘솔은 에이전트가 그 프로세스가 없어졌다고 보고할 때까지 정지 명령을 다시 보내며(정지에 다시 응답해도 닫히지"
        + " 않음), 그때까지 해당 로봇에 하트비트를 보내지 않습니다. 로봇이 스스로 멈추기를 기다리지 마십시오. 에이전트의"
        + " 정지가 아직 그 프로세스를 끝내지 못했습니다.",
      "banner.many_pages": "이 쇼의 페이지가 {pages}개 열려 있으며 콘솔은 {limit}개까지만 받습니다. 브라우저는 모든"
        + " 페이지를 합쳐 연결 6개만 쓰고 페이지마다 1개를 계속 사용합니다. 전체 정지가 항상 빈 연결을 쓸 수 있도록"
        + " 필요 없는 페이지를 닫으십시오.",
      "banner.venue_error": "이 공연장의 저장된 음향 지연 값을 사용할 수 없습니다: {text}",
      "banner.durations_differ": "로봇들의 모션 길이가 서로 다릅니다: {details}.",
      "banner.venue_dirty": "입력란의 음향 지연 값이 저장되지 않았습니다. 쇼는 저장된 값을 사용합니다.",
      "audio.title": "음악",
      "audio.enable": "오디오 켜기",
      "audio.enable_again": "오디오 다시 켜기",
      "audio.stop_music": "음악 정지",
      "audio.file": "{file}, 동작 시작 시 곡 위치 {position}",
      "audio.loading": "곡을 불러오는 중 ...",
      "audio.decoding": "곡을 디코딩하는 중 ...",
      "audio.error": "곡을 재생할 수 없습니다: {error}",
      "audio.decoded": "곡 디코딩 완료 ({duration}, {rate} Hz, {channels} ch). 오디오 켜기를 누르십시오.",
      "audio.enabled": "오디오 켜짐. 곡 디코딩 완료 ({duration}, {rate} Hz, {channels} ch).",
      "audio.scheduled": "음악 예약됨: {seconds} s 후 시작.",
      "audio.playing": "음악 재생 중: {position} / {duration}.",
      "audio.ended": "곡이 끝났습니다.",
      "audio.stopped": "음악 정지됨.",
      "audio.numbers": "오디오 시계 {rate} Hz, 기본 지연 {base}, 출력 지연 {output} (표시만 하고 사용하지 않음);"
        + " 매핑: {mapping}",
      "audio.mapping.output_timestamp": "출력 타임스탬프, 편차 {spread}",
      "audio.mapping.clocks": "오디오 시계와 페이지 시계의 대응, 편차 {spread}",
      "audio.mapping.fallback": "대체 방식(출력 타임스탬프 없음): 현재 시각에서 보고된 지연을 뺌",
      "audio.mapping.none": "아직 측정되지 않음",
      "audio.latency_note": "이 브라우저의 타임스탬프에는 음향 장치의 지연(보고값 {output})이 포함되지 않습니다. 이"
        + " 브라우저와 이 음향 장치로 공연장 음향 지연을 보정하십시오.",
      "audio.latency_note.clocks": "이 페이지는 이 브라우저에 출력 타임스탬프와 음향 장치의 지연을 묻지 않습니다. 물으면"
        + " Firefox 페이지가 멈출 수 있기 때문입니다. 음악은 오디오 시계만으로 예약하므로, 이 브라우저와 이 음향 장치로"
        + " 공연장 음향 지연을 보정하지 않으면 그 지연만큼 늦게 나갑니다.",
      "audio.join": "쇼가 진행 중인데 이 페이지에서 아직 음악이 나오지 않습니다. 오디오 켜기를 누르면 곡의 현재 위치부터"
        + " 재생합니다.",
      "audio.re_enable.device": "이 PC의 음향 장치가 바뀌었습니다. 출력을 확인하고 오디오 다시 켜기를 누르십시오.",
      "audio.re_enable.state": "오디오 출력 상태가 {state}입니다. 오디오 다시 켜기를 누르십시오.",
      "audio.re_enable.show": "쇼 도중 음향 출력이 바뀌었습니다. 음악이 나오지 않거나 늦을 수 있습니다.",
      "audio.schedule_failed": "음악이 예약되지 않았습니다: {error} 콘솔이 시작 전에 모든 로봇을 정지합니다.",
      "audio.error.not_ready": "오디오가 켜져 있지 않습니다.",
      "audio.error.clock": "콘솔 시계를 측정하지 못했습니다.",
      "audio.error.late": "오디오 시계 기준으로 시작까지 {ahead} s밖에 남지 않았습니다.",
      "audio.error.over": "곡이 시작 위치보다 짧습니다.",
      "audio.error.console": "콘솔이 확인을 받지 않았습니다 ({error}).",
      "audio.need": "음악: {reason}",
      "audio.need.loading": "곡이 아직 디코딩되지 않음",
      "audio.need.enable": "오디오 켜기를 누르십시오",
      "audio.need.clock": "이 페이지가 아는 콘솔 시계의 불확도가 ±{uncertainty}(왕복 {rtt}, 이 브라우저의 시계 눈금"
        + " {step})로 기준 {gate}을(를) 넘습니다. 시계를 숨기는 브라우저로는 음악을 맞출 수 없으니 일반 브라우저"
        + " 프로필을 사용하십시오",
      "audio.need.clock_unknown": "이 페이지가 아직 콘솔 시계를 측정하지 못함",
      "venue.title": "이 공연장의 음향 지연",
      "venue.trim": "출력 트림 [ms]",
      "venue.bias": "지연 바이어스 [ms]",
      "venue.device": "음향 장치(메모)",
      "venue.help": "출력 트림: 소리가 이 PC에서 귀까지 가는 데 걸리는 시간(사운드 카드, 케이블 또는 무선, 앰프, 공기)."
        + " 음악을 그만큼 일찍 보냅니다. 지연 바이어스: 음악이 동작보다 늦게 들려도 되는 시간. 쇼에만 적용되며 보정용"
        + " 클릭음에는 적용되지 않습니다.",
      "venue.save": "입력값으로 저장",
      "venue.save_calibrated": "보정값으로 저장",
      "venue.revert": "저장된 값으로 되돌리기",
      "venue.stored": "저장값: 출력 트림 {trim}, 지연 바이어스 {bias}; 보정 시각 {when}{device}.",
      "venue.stored_uncalibrated": "저장값: 출력 트림 {trim}, 지연 바이어스 {bias}; 보정되지 않음.",
      "venue.saved": "저장했습니다.",
      "venue.invalid": "출력 트림과 지연 바이어스는 −1000~1000 ms 사이의 숫자여야 합니다.",
      "calibration.start": "클릭음 시작",
      "calibration.stop": "클릭음 정지",
      "calibration.flash": "번쩍",
      "calibration.help": "1초마다 클릭음이 나고, 클릭음이 들려야 하는 순간에 이 칸이 번쩍입니다. 관객 위치에서 들으면서"
        + " 클릭음과 번쩍임이 일치할 때까지 출력 트림을 조정한 뒤 보정값으로 저장하십시오. 클릭음은 출력 트림만큼만 일찍"
        + " 보냅니다. 지연 바이어스는 클릭음에 들어가지 않으며 쇼에만 적용됩니다. 번쩍임 자체는 화면 지연(1~3프레임)만큼"
        + " 늦습니다.",
      "calibration.status": "클릭 {count}; 박자보다 {trim} 일찍 전송(출력 트림. 지연 바이어스는 클릭음에 적용되지"
        + " 않음); 매핑: {mapping}",
      "calibration.need_audio": "먼저 오디오 켜기를 누르십시오.",
      "robots.title": "로봇",
      "robot.hardware": "하드웨어",
      "robot.bundle": "번들",
      "robot.run": "실행",
      "robot.clock": "시계",
      "robot.link": "연결",
      "robot.result": "최근 결과",
      "robot.hardware.value": "{reported} (기대값: {expected})",
      "robot.hardware.any": "제한 없음",
      "robot.bundle.value": "{bundle}, sha256 {sha}",
      "robot.run.value": "{mode}, 속도 ×{speed}, 스테이지 ±{x} × ±{y} m, 모션 {duration} s ({start} s부터)",
      "robot.run.dry": "드라이런(동작 없음)",
      "robot.clock.value": "오프셋 {offset} s ± {uncertainty}, 왕복 {rtt}, {age} s 전 측정",
      "robot.clock.none": "아직 측정되지 않음(ARM과 GO 때 측정)",
      "robot.link.value": "{age} s 전 응답; 에이전트가 콘솔 신호를 받은 지 {heartbeat} s",
      "robot.link.none": "응답 없음",
      "robot.link.stale": "콘솔에서 데이터 없음",
      "robot.result.none": "없음",
      "robot.result.value": "{outcome}{reason}; 시작 지연 {step0}, 첫 명령 전송 {first}(시작 시각 기준), 최대 슬립"
        + " {slip}, 종료 위치 변화 {displacement}",
      "robot.result.health": "최고 온도 관절 {joint} {temperature} °C; 배터리 {low}–{high} V",
      "robot.result.warning": "경고: {text}",
      "robot.not_restored": "복원되지 않은 파라미터: {list}",
      "robot.ready": "쇼 준비 완료",
      "robot.offline": "에이전트 응답 없음",
      "robot.refuses": "이 콘솔을 거부함",
      "robot.state.hint.IDLE": "준비되지 않음",
      "robot.state.hint.DONE": "준비되지 않음(이전 실행 종료)",
      "robot.state.hint.CHECKING": "점검 실행 중",
      "robot.state.hint.PREPARING": "준비 중: 시작 자세로 이동",
      "robot.state.hint.READY": "시작 대기 중",
      "robot.ready_remaining": "시작 가능 시간 {seconds} s 남음",
      "robot.state.hint.ARMED": "ARM 상태",
      "robot.state.hint.COUNTDOWN": "시작 시각 대기 중",
      "robot.state.hint.DANCING": "춤추는 중",
      "robot.question": "댄스 프로세스의 질문: “{text}”",
      "robot.tick.view": "이 로봇이 보이고 주변에 사람과 장애물이 없습니다",
      "robot.tick.mark": "로봇이 바닥 표시 위에 있습니다",
      "robot.check": "점검",
      "robot.prepare": "준비",
      "robot.cancel": "시작 취소",
      "robot.stuck": "정지 후에도 댄스 프로세스가 끝나지 않음",
      "robot.stop.pending": "정지 명령을 보냈으나 아직 응답이 없습니다({seconds} s 동안 {attempts}회 전송). 콘솔이 다시"
        + " 보냅니다.",
      "robot.stop.unconfirmed": "이 로봇의 정지가 확인되지 않았습니다({seconds} s 동안 {attempts}회 전송): {detail}."
        + " 로봇이 계속 움직이면 비상 정지 스위치를 누르십시오. 콘솔은 에이전트가 응답할 때까지 정지 명령을 다시 보내며,"
        + " 그때까지 이 로봇에 하트비트를 보내지 않습니다.",
      "robot.stop.reopened": "이 로봇의 정지가 다시 열렸습니다({seconds} s 동안 {attempts}회 전송): {detail}. 로봇이"
        + " 계속 움직이면 비상 정지 스위치를 누르십시오. 콘솔은 에이전트가 그 댄스 프로세스가 없어졌다고 보고할 때까지"
        + " 정지 명령을 다시 보내며(정지에 다시 응답해도 닫히지 않음), 그때까지 이 로봇에 하트비트를 보내지 않습니다.",
      "stale.value": "마지막으로 받은 상태: {text}",
      "hold.hint": "1초간 길게 누르기",
      "show.title": "쇼",
      "show.state": "상태",
      "show.arm": "ARM",
      "show.disarm": "ARM 해제",
      "show.go": "GO",
      "show.hint.SETUP": "모든 로봇을 준비하십시오.",
      "show.hint.READY": "모든 로봇이 준비되었습니다. ARM을 길게 누른 뒤 GO를 길게 누르십시오.",
      "show.hint.ARMED": "ARM 상태: GO를 누르면 {lead} s 카운트다운이 시작됩니다. ARM은 {seconds} s 후 해제됩니다.",
      "show.hint.COUNTDOWN": "카운트다운 중.",
      "show.hint.RUNNING": "쇼 진행 중.",
      "show.hint.FINISHED": "쇼 종료: {outcome}.",
      "show.hint.FINISHED.none": "쇼가 끝났습니다.",
      "show.robot_not_ready": "{robot}: {reason}",
      "show.clock.before": "시작까지",
      "show.clock.after": "시작 후 경과",
      "show.clock.idle": "시작 시각 없음",
      "show.clock.stale": "갱신 중단: 콘솔에서 마지막으로 받은 시각",
      "show.problems.more": "▼ 아래에 더 있습니다. 이 목록을 스크롤하십시오.",
      "show.last_stop": "최근 정지 {seconds} s 전 ({cause}{text}): {robots}",
      "show.stop.stopped": "{robot} 정지됨",
      "show.stop.pending": "{robot} 아직 응답 없음",
      "show.stop.unconfirmed": "{robot} 확인되지 않음({attempts}회 전송: {detail})",
      "result.title": "최근 쇼",
      "result.robot": "로봇",
      "result.outcome": "결과",
      "result.step0": "시작 지연(스텝 0)",
      "result.first_command": "첫 명령 전송(시작 시각 기준)",
      "result.slip": "최대 스케줄 슬립",
      "result.drift": "시계 드리프트",
      "result.displacement": "종료 위치 변화",
      "result.summary": "결과: {outcome}",
      "result.partial": " (결과 수신 중)",
      "result.lost": "응답 없음",
      "result.audio": "음악: 예약 자체 점검값은 목표 대비 {target} (시작 시각 대비 {t0})입니다. 이 값은 곡이 늦게"
        + " 합류한 경우만 보여 주며 브라우저나 음향 장치의 지연은 보여 주지 않습니다. 오디오 시계 드리프트 {drift} /"
        + " {span} s (타임스탬프 {pairs}개).",
      "result.audio.carried": "출력 타임스탬프에 포함된 지연 {carried}, 브라우저가 보고한 출력 지연 {output}.",
      "result.audio.unknown": "페이지는 브라우저의 출력 지연을 알지 못합니다. 공연장 출력 트림에 들어 있지 않다면 음악은 그"
        + " 지연만큼 늦게 나갔습니다.",
      "result.audio.none": "음악: 페이지가 예약을 보고하지 않았습니다.",
      "result.log": "쇼 로그: {path}",
      "result.log_error": "쇼 로그를 기록하지 못했습니다: {error}",
      "log.title": "콘솔 로그",
      "command.failed": "{error}",
      "command.unreachable": "콘솔이 응답하지 않았습니다 ({error}).",
      "console.not_this_robot": "이 콘솔은 이 로봇에 명령하거나 이 로봇을 정지시킬 수 없습니다: 이름 불일치 또는 다른 키"
        + " 파일(프리셋의 로봇 이름이 에이전트의 --name과 같아야 하며 양쪽이 같은 키 파일을 써야 합니다). 바로잡기 전에는"
        + " 비상 정지 스위치로만 이 로봇을 정지할 수 있습니다",
      "console.stop_not_confirmed": "정지가 확인되지 않음: 에이전트가 응답하거나 댄스 프로세스가 없다고 보고할 때까지"
        + " 콘솔이 정지 명령을 다시 보내며, 그때까지 로봇에 하트비트를 보내지 않습니다",
      "console.stop_open_again": "정지가 다시 열림: 에이전트가 정지에 응답했지만 끝났어야 할 댄스 프로세스를 여전히"
        + " 보고합니다(응답했으나 계속 춤추는 중). 에이전트가 그 프로세스가 없어졌다고 보고할 때까지 콘솔이 정지 명령을"
        + " 다시 보내며, 그때까지 로봇에 하트비트를 보내지 않습니다",
      "console.unsigned_refusal": "HTTP 상태 {status}, 에이전트의 서명이 없는 응답(네트워크의 다른 장치가 보냈거나, 요청을"
        + " 읽지 못했거나 확인하지 못한 에이전트가 보낸 응답)",
      "console.protocol_mismatch": "에이전트는 프로토콜 {agent}, 이 콘솔은 프로토콜 {console}을(를) 사용합니다: 양쪽을 같은"
        + " 버전의 쇼 소프트웨어로 업데이트하십시오. 그때까지 이 콘솔은 이 로봇을 ARM하지 않습니다",
      "console.not_this_robot.short": "이 콘솔은 이 로봇에 명령하거나 이 로봇을 정지시킬 수 없습니다: 이름 불일치 또는"
        + " 다른 키 파일(로봇 카드 참조)",
      "console.stop_not_confirmed.short": "정지가 확인되지 않음(로봇 카드 참조)",
      "console.stop_open_again.short": "정지가 다시 열림: 응답했으나 계속 춤추는 중(로봇 카드 참조)",
      "console.no_answer": "응답 없음. 명령이 {seconds} s 안에 실행될 수 있으니 로봇을 지켜보십시오",
      "console.other_name": "{address}의 에이전트 이름이 {expected}이(가) 아니라 {reported}임",
      "unsaved": "쇼가 ARM 상태이거나 진행 중입니다. 이 페이지를 닫으면 하트비트가 끊겨 로봇이 정지합니다.",
      "none": "–",
    },
  };

  let language = "en";

  function t(key, values) {
    const table = STRINGS[language] || STRINGS.en;
    let text = Object.prototype.hasOwnProperty.call(table, key) ? table[key] : STRINGS.en[key];
    if (text === undefined) return key;
    if (values) {
      for (const name of Object.keys(values)) text = text.split(`{${name}}`).join(String(values[name]));
    }
    return text;
  }

  // ---------------------------------------------------------------- small helpers

  const $ = (id) => document.getElementById(id);

  function make(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
  }

  /* Text is only written when it changed: an unchanged live region is not read out again, and a button that is
     being held is not rebuilt under the finger. */
  function setText(element, text) {
    if (element.textContent !== text) element.textContent = text;
  }

  function setHidden(element, hidden) {
    if (element.hidden !== hidden) element.hidden = hidden;
  }

  function setList(list, lines) {
    const present = Array.from(list.children, (item) => item.textContent);
    if (present.length === lines.length && present.every((line, index) => line === lines[index])) return;
    list.replaceChildren(...lines.map((line) => make("li", "", line)));
  }

  /* A list of problems: {text, loud}. A loud one is a problem the operator must not read over. */
  function setProblems(list, problems) {
    const mark = (loud, text) => `${loud ? "!" : " "}${text}`;
    const present = Array.from(list.children, (item) => mark(item.classList.contains("loud"), item.textContent));
    const wanted = problems.map((problem) => mark(problem.loud, problem.text));
    if (present.length === wanted.length && present.every((line, index) => line === wanted[index])) return;
    list.replaceChildren(...problems.map((problem) => make("li", problem.loud ? "loud" : "", problem.text)));
  }

  /* What an agent reports is not signed: every value of it is checked before it is used and shown as text only. */
  function number(value) {
    return typeof value === "number" && Number.isFinite(value) ? value : null;
  }

  function shown(value, limit = 200) {
    if (value === null || value === undefined) return t("none");
    const text = typeof value === "string" ? value : JSON.stringify(value);
    return text.length > limit ? `${text.slice(0, limit)}…` : text;
  }

  function fixed(value, digits) {
    const checked = number(value);
    return checked === null ? t("none") : checked.toFixed(digits).replace("-", "−");
  }

  function milliseconds(seconds, digits = 1) {
    const checked = number(seconds);
    return checked === null ? t("none") : `${(1000 * checked).toFixed(digits).replace("-", "−")} ms`;
  }

  function signedMilliseconds(seconds) {
    const checked = number(seconds);
    if (checked === null) return t("none");
    return `${checked >= 0 ? "+" : "−"}${Math.abs(1000 * checked).toFixed(1)} ms`;
  }

  function minutes(seconds) {
    const checked = number(seconds);
    if (checked === null) return t("none");
    const whole = Math.max(0, Math.floor(checked));
    return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
  }

  function randomId() {
    const bytes = new Uint8Array(12);
    crypto.getRandomValues(bytes);
    return Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
  }

  // ---------------------------------------------------------------- texts of the console

  /*
   * The console words its problems and refusals in English. The few of them that decide whether a robot can be
   * stopped, or whether a command may still be carried out, are given in the page's language: each is known by
   * its wording, and the page's own string takes its place inside the console's sentence. Everything else, and
   * a wording the page does not know, is shown as the console sent it.
   */
  const QUOTED_NAME = String.raw`'[^']*'|[^\s,;.]+`;
  /* A name as the console writes it: in quotes, or the bare word of an agent that reports none. */
  const NOT_THIS_ROBOT = "console.not_this_robot";
  const STOP_NOT_CONFIRMED = "console.stop_not_confirmed";
  const STOP_OPEN_AGAIN = "console.stop_open_again";
  const CONSOLE_TEXTS = [
    {
      key: NOT_THIS_ROBOT,
      loud: true,
      pattern: /this console cannot command or stop this robot: name mismatch or another key(?: \([^)]*\))?/,
    },
    {
      key: STOP_NOT_CONFIRMED,
      loud: true,
      pattern: /its stop is not confirmed(?:: the stop is sent again until [^;]*? until then)?/,
    },
    {
      // the words after the colon may change with the console: whatever follows up to the end of the console's
      // sentence (the end of the text, or the sentence a refusal adds) is the same statement, and the page's
      // own takes its place
      key: STOP_OPEN_AGAIN,
      loud: true,
      pattern: /its stop is open again(?::.*?(?=\. The |$))?/,
    },
    {
      key: "console.unsigned_refusal",
      loud: true,
      pattern: /HTTP status (?<status>\d+), not signed by the agent(?: \([^)]*\))?/,
    },
    {
      key: "console.protocol_mismatch",
      loud: true,
      pattern: /agent speaks protocol (?<agent>\d+), this console (?<console>\d+): update both/,
    },
    {
      key: "console.no_answer",
      loud: true,
      pattern: /no answer; it may still be carried out within (?<seconds>[0-9.]+) s/,
    },
    {
      key: "console.other_name",
      loud: false,
      pattern: new RegExp(
        String.raw`the agent at (?<address>\S+) calls itself (?<reported>${QUOTED_NAME}),`
          + String.raw` not (?<expected>${QUOTED_NAME})`,
      ),
    },
  ];

  /*
   * A text of the console in the page's language: {text, keys}, keys naming the known wordings found in it.
   * `short` takes a wording's short form where it has one: for the list of the show, which has little room and
   * stands next to the robot's card with the whole sentence.
   */
  function consoleText(text, { short = false } = {}) {
    let result = typeof text === "string" ? text : shown(text, 400);
    const keys = [];
    for (const known of CONSOLE_TEXTS) {
      const found = known.pattern.exec(result);
      if (!found) continue;
      keys.push(known.key);
      const brief = `${known.key}.short`;
      const key = short && Object.prototype.hasOwnProperty.call(STRINGS.en, brief) ? brief : known.key;
      result = result.slice(0, found.index) + t(key, found.groups) + result.slice(found.index + found[0].length);
    }
    return { text: result, keys };
  }

  function loudText(keys) {
    return CONSOLE_TEXTS.some((known) => known.loud && keys.includes(known.key));
  }

  // ---------------------------------------------------------------- the console's API

  const token = new URLSearchParams(location.search).get("token") || "";
  /* One id per page load, never one that was stored: the console tells the controlling page from the ones that
     watch by it, and two pages that live at the same time must not be one page to it. */
  const pageId = randomId();
  const followedPage = followPage();
  /* The id of the page load that this one follows in its tab, or null. */
  let namesFollowedPage = followedPage !== null;
  /* Whether the next event stream names the followed page to the console. */
  let tabStorageWorks = storageKeeps(() => sessionStorage);
  /* Whether the tab's storage takes this page's id; without it the load that follows this one names no page. */
  let pageRemembered = false;

  /*
   * The id of the page load that the console let in last in this tab, or null. A browser keeps sessionStorage
   * for a tab over a reload: the page that is loaded again names the page it was, and the console hands it the
   * controller's place when that page leaves at that moment, so that a reload does not take the operator from
   * a show. A browser also copies sessionStorage into a duplicated tab: the copy names a page that lives on,
   * and gets nothing for it. A tab that is opened new names no page.
   */
  function followPage() {
    let stored = null;
    try {
      stored = sessionStorage.getItem(PAGE_KEY);
    } catch (error) {
      // a browser that keeps nothing for this page: loaded again, the page is a new page to the console
    }
    return typeof stored === "string" && PAGE_ID.test(stored) ? stored : null;
  }

  /*
   * Leave this load's id for the load that follows it in the tab. Done when the console has let the page in
   * (its first state), not at load: a load that is replaced before its stream came is a page the console never
   * saw, and the load after it must still name the one the console knows.
   */
  function rememberPage() {
    if (pageRemembered) return;
    pageRemembered = true;
    try {
      sessionStorage.setItem(PAGE_KEY, pageId);
    } catch (error) {
      tabStorageWorks = false;
    }
  }

  /*
   * Whether a storage takes a value and gives it back. `open` returns the storage: a browser may have none
   * (null), may throw when the page reads the property, or may refuse every write (switched off, or full).
   */
  function storageKeeps(open) {
    try {
      const storage = open();
      const value = String(Date.now());
      storage.setItem(STORAGE_PROBE_KEY, value);
      const kept = storage.getItem(STORAGE_PROBE_KEY) === value;
      storage.removeItem(STORAGE_PROBE_KEY);
      return kept;
    } catch (error) {
      return false;
    }
  }

  class ApiError extends Error {
    constructor(message, status) {
      super(message);
      this.status = status;
    }
  }

  async function post(path, body, options = {}) {
    let response;
    try {
      response = await fetch(path, {
        method: "POST",
        headers: { [TOKEN_HEADER]: token, [CLIENT_HEADER]: pageId, "Content-Type": "application/json" },
        body: JSON.stringify(body || {}),
        cache: "no-store",
        keepalive: Boolean(options.keepalive),
        signal: options.signal,
      });
    } catch (error) {
      throw new ApiError(t("command.unreachable", { error: error.message || String(error) }), 0);
    }
    let answer = {};
    try {
      answer = await response.json();
    } catch (error) {
      answer = {};
    }
    if (!response.ok) {
      const text = typeof answer.error === "string" ? consoleText(answer.error).text : `HTTP ${response.status}`;
      throw new ApiError(t("command.failed", { error: text }), response.status);
    }
    return answer;
  }

  // ---------------------------------------------------------------- state of the page

  const alive = { underWay: false, sent: 0, answered: 0 };

  /*
   * Tell the console that this page lives. It is sent by the page's own thread, by a timer of start(), and by
   * nothing that runs beside it: a page that stands still (a frozen or sleeping browser) then sends none,
   * although the browser keeps its event stream open, and the console ends the heartbeats as for a page that
   * was closed. The role this page was told last decides whether it sends, also while no state comes: the
   * console may be silent on the stream and still count the signs. Only the page that controls the show is
   * held to them; a page the console took for closed sends too, which is how the console learns that it is
   * back. Nothing queues: while one sign is under way the next is left out.
   */
  function sendAlive() {
    if (alive.underWay || state === null || !state.page) return;
    if (state.page.controller !== true && state.page.silenced !== true) return;
    alive.underWay = true;
    alive.sent += 1;
    const abort = new AbortController();
    const timer = setTimeout(() => abort.abort(), ALIVE_TIMEOUT_MS);
    fetch("/api/alive", {
      method: "POST",
      headers: { [TOKEN_HEADER]: token, [CLIENT_HEADER]: pageId, "Content-Type": "application/json" },
      body: "{}",
      cache: "no-store",
      signal: abort.signal,
    })
      .then((response) => (response.ok ? response.json() : null))
      .then((answer) => {
        alive.answered += 1;
        if (answer && answer.silenced === true) noteSilence();
      })
      .catch(() => {
        // a sign that did not arrive is not sent again: the next one is due
      })
      .finally(() => {
        clearTimeout(timer);
        alive.underWay = false;
      });
  }

  /* The console took this page for closed. The page keeps that for the operator, who was not looking at it when
     it happened: by the time the page moves again the console may have given it the control back. */
  function noteSilence() {
    if (silencedAt !== null) return;
    silencedAt = new Date();
    render();
  }

  let state = null;
  /* The last state the console sent; null before the first one. */
  let stateAt = -Infinity;
  /* Page clock when it arrived [ms]. */
  let stateWall = null;
  /* The time of day when it arrived, for the operator. */
  let streamRefused = false;
  let noRoom = null;
  /* The console lets no further page in: {pages, limit}; null while this page has, or may have, a stream. */
  let silencedAt = null;
  /* The time of day at which this page learned that the console had taken it for closed because it gave no sign
     of life; null when that did not happen, and again from the page's next Arm on. */
  const busy = new Set();
  /* Commands that are on their way: their buttons wait for the answer. */
  const holds = new Map();
  /* button -> the function that ends a hold in progress. */

  function connected() {
    return state !== null && performance.now() - stateAt < STREAM_SILENCE_MS;
  }

  function controlling() {
    return connected() && state.page && state.page.controller === true;
  }

  function showState() {
    return state ? state.show.state : "";
  }

  function inShow() {
    return showState() === "COUNTDOWN" || showState() === "RUNNING";
  }

  // ---------------------------------------------------------------- console clock <-> page clock

  const consoleClock = { offset: null, rtt: null, at: -Infinity, pending: null, step: null };
  /* offset: console clock [s] minus page clock [s], from the exchange with the shortest round trip.
     step: the step in which this browser's performance.now() moves [ms]. */

  /*
   * The step in which a clock moves [ms]: the smallest difference between two readings that differ. A browser
   * rounds performance.now() (Firefox to 1 ms; a profile that hides its clock from web sites to 16.7 ms or more),
   * and a round trip that is shorter than the step measures as zero: the step bounds what the page can know of
   * the console's clock, whatever the round trip says. Reads the clock in a loop for at most `limit` ms.
   */
  function measureTimerStep(now = () => performance.now(), limit = TIMER_STEP_PROBE_MS) {
    const began = now();
    let last = began;
    let step = Infinity;
    let seen = 0;
    // the count bounds the loop on a clock that does not move at all
    for (let reads = 0; reads < 2e6 && seen < TIMER_STEPS_SEEN; reads += 1) {
      const read = now();
      if (read !== last) {
        step = Math.min(step, Math.abs(read - last));
        last = read;
        seen += 1;
      }
      if (read - began > limit) break;
    }
    return Number.isFinite(step) ? step : limit;
  }

  /* How well the page knows the console's clock [s]: half the round trip, and never better than half a step of
     its own clock. null before the first measurement. */
  function pageClockUncertainty() {
    if (consoleClock.rtt === null) return null;
    return Math.max(consoleClock.rtt / 2, (consoleClock.step || 0) / 2000);
  }

  function measureConsoleClock(count = CLOCK_EXCHANGES) {
    if (consoleClock.pending) return consoleClock.pending;
    consoleClock.pending = (async () => {
      let best = null;
      // the first exchange may have to open the connection: it warms up and does not count
      for (let index = 0; index <= count; index += 1) {
        const sent = performance.now();
        const response = await fetch("/api/time", { headers: { [TOKEN_HEADER]: token }, cache: "no-store" });
        const received = performance.now();
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const reply = await response.json();
        const arrived = number(reply.t_receive);
        const left = number(reply.t_send);
        if (index === 0 || arrived === null || left === null || left < arrived) continue;
        // a browser rounds its clock (Firefox to 1 ms), so a round trip on this PC may read as zero
        const rtt = Math.max(0, (received - sent) / 1000 - (left - arrived));
        if (best === null || rtt < best.rtt) {
          best = { rtt, offset: (arrived - sent / 1000 + (left - received / 1000)) / 2 };
        }
      }
      if (best === null) throw new Error("no usable exchange");
      consoleClock.offset = best.offset;
      consoleClock.rtt = best.rtt;
      consoleClock.at = performance.now();
      return best;
    })().finally(() => {
      consoleClock.pending = null;
    });
    return consoleClock.pending;
  }

  function consoleNow() {
    return consoleClock.offset === null ? null : performance.now() / 1000 + consoleClock.offset;
  }

  /* Page clock [ms] at which the console clock reads console_time [s]. */
  function toPageTime(consoleTime) {
    return (consoleTime - consoleClock.offset) * 1000;
  }

  // ---------------------------------------------------------------- audio: context, song, output mapping

  const audio = {
    context: null,
    gain: null,
    buffer: null,
    load: "none",
    /* none | loading | decoding | decoded | error */
    loadError: "",
    enabled: false,
    /* The operator pressed Enable audio and nothing called it into question since. */
    re_enable: null,
    /* Why Enable audio must be pressed again: {reason: "device" | "state", state}. */
    reads: [],
    /* Recent output reads: {context, performance, current, now, latency, clocks} (see readOutput). */
    reportedLatency: null,
    /* The output latency the browser reported with the last output read [s]; null when it reported none. */
    readTimer: null,
    mapping: null,
    song: null,
    /* The song of a show: {showId, source, when, position, joined, state: scheduled | playing | ended}. */
    lastSong: "idle",
    silenced: null,
    /* Id of the show whose music the operator stopped here: it is not started again. */
    scheduling: false,
    scheduleError: null,
    log: [],
    logTimer: null,
    stampTimer: null,
  };

  function logAudio(entry) {
    const now = performance.now();
    audio.log.push({ ...entry, perf_now: now, console_time: consoleNow(), wall_time: new Date().toISOString() });
    if (audio.log.length > 2000) audio.log.splice(0, audio.log.length - 2000);
  }

  async function flushAudioLog() {
    if (!audio.log.length || !connected()) return;
    const entries = audio.log.splice(0, AUDIO_LOG_BATCH);
    try {
      await post("/api/audio_log", { entries });
    } catch (error) {
      // what the console did not take is offered again with the next batch
      audio.log.unshift(...entries);
    }
  }

  function createContext() {
    const Context = window.AudioContext || window.webkitAudioContext;
    if (!Context) return false;
    // "playback": the browser may use larger buffers, which keeps the song free of drop-outs; the delay this
    // adds is part of the output timestamps and so of the start time
    audio.context = new Context({ latencyHint: "playback" });
    audio.gain = audio.context.createGain();
    audio.gain.connect(audio.context.destination);
    audio.context.addEventListener("statechange", onContextState);
    audio.reads = [];
    audio.reportedLatency = null;
    return true;
  }

  async function loadSong() {
    if (audio.load !== "none") return;
    if (!audio.context && !createContext()) {
      audio.load = "error";
      audio.loadError = t("fatal.browser");
      return;
    }
    audio.load = "loading";
    render();
    try {
      const response = await fetch("/api/audio", { headers: { [TOKEN_HEADER]: token }, cache: "no-store" });
      if (!response.ok) {
        let text = `HTTP ${response.status}`;
        try {
          text = (await response.json()).error || text;
        } catch (error) {
          // the status says enough
        }
        throw new Error(text);
      }
      const bytes = await response.arrayBuffer();
      audio.load = "decoding";
      render();
      audio.buffer = await audio.context.decodeAudioData(bytes);
      audio.load = "decoded";
      logAudio({
        kind: "decoded",
        duration: audio.buffer.duration,
        sample_rate: audio.buffer.sampleRate,
        channels: audio.buffer.numberOfChannels,
      });
    } catch (error) {
      audio.load = "error";
      audio.loadError = error.message || String(error);
    }
    render();
  }

  /* The audio numbers for the page and its log. The output latency is the one the last output read took: a
     render or a log entry never asks the audio output itself (see asksOutput). */
  function latencies() {
    const context = audio.context;
    return {
      sample_rate: context ? context.sampleRate : null,
      base_latency: context ? number(context.baseLatency) : null,
      output_latency: audio.reportedLatency,
      context_state: context ? context.state : null,
    };
  }

  function audioReady() {
    return Boolean(
      audio.buffer && audio.context && audio.context.state === "running" && audio.enabled && !audio.re_enable,
    );
  }

  async function enableAudio() {
    if (!audio.context || audio.context.state === "closed") {
      if (!createContext()) return;
    }
    try {
      await audio.context.resume();
    } catch (error) {
      audio.re_enable = { reason: "state", state: audio.context.state };
      render();
      return;
    }
    audio.enabled = audio.context.state === "running";
    audio.re_enable = audio.enabled ? null : { reason: "state", state: audio.context.state };
    if (audio.enabled) {
      // reads from before may belong to another sound device
      audio.reads = [];
      audio.reportedLatency = null;
      audio.mapping = null;
      startOutputReads();
      // the log entry names what the first read of this output found
      outputMapping();
      logAudio({ kind: "enabled", ...latencies() });
    }
    render();
  }

  function onContextState() {
    const context = audio.context;
    logAudio({ kind: "statechange", state: context.state });
    if (audio.enabled && context.state !== "running") {
      audio.re_enable = { reason: "state", state: context.state };
      // a song that is scheduled or playing has nobody to press a button for it
      if (audio.song && context.state !== "closed") context.resume().catch(() => {});
    }
    render();
  }

  function onDeviceChange() {
    logAudio({ kind: "devicechange", ...latencies() });
    if (audio.enabled) audio.re_enable = { reason: "device" };
    render();
  }

  /*
   * Whether the page may ask a browser's audio context for its output latency and its output timestamps: every
   * browser but Firefox. In Firefox both questions end in one call that waits for the browser's audio process
   * while it holds a lock of the audio graph (Mozilla bug 2087988, seen in Firefox 162 on Linux with PulseAudio).
   * An audio callback that is under way then waits for that lock, the audio process waits for the callback, and
   * the page stands still for good: no state is drawn any more and STOP ALL does nothing, while its event stream
   * stays open and keeps the heartbeats going. Each question that Firefox has no answer ready for is a small
   * chance of that, and a page that plays music cannot do without one, so a Firefox is never asked. Nothing is
   * lost for the timing: the pair Firefox gives is its audio clock and the page clock, both moved back by the
   * output latency, which is the line the two clocks give when the page reads them itself. Only the reported
   * output latency stays unknown there; it is shown and logged, never used.
   */
  function asksOutput(userAgent) {
    // "Gecko/" with a build date names Firefox and its kin; other browsers write "like Gecko"
    return !/\bGecko\/\d/.test(userAgent);
  }

  const ASKS_OUTPUT = asksOutput(navigator.userAgent);

  /*
   * One read of the audio output's clock: {context, performance, current, now, latency, clocks}. context [s]
   * and performance [ms] are a pair of an audio time and the page time at which that sample leaves the audio
   * device, as the browser gives it; current and now are the audio clock and the page clock at the read, and
   * latency is the output latency the browser reports [s]. A browser that is not asked (asks false) gives the
   * two clocks as its pair (clocks true) and no latency.
   */
  function readOutput(context, asks) {
    if (!asks) {
      const current = context.currentTime;
      const now = performance.now();
      return { context: current, performance: now, current, now, latency: null, clocks: true };
    }
    let stamp = null;
    try {
      stamp = context.getOutputTimestamp ? context.getOutputTimestamp() : null;
    } catch (error) {
      stamp = null;
    }
    return {
      context: stamp ? number(stamp.contextTime) : null,
      performance: stamp ? number(stamp.performanceTime) : null,
      current: context.currentTime,
      now: performance.now(),
      latency: number(context.outputLatency),
      clocks: false,
    };
  }

  function takeOutputRead() {
    const context = audio.context;
    if (!context || context.state !== "running") return;
    const read = readOutput(context, ASKS_OUTPUT);
    audio.reportedLatency = read.latency;
    audio.reads.push(read);
    if (audio.reads.length > OUTPUT_READS_KEPT) audio.reads.shift();
  }

  function startOutputReads() {
    if (audio.readTimer !== null) return;
    const [shortest, longest] = OUTPUT_READ_GAP_MS;
    const next = () => {
      // the mapping is worked out all the time, so that a browser without output timestamps shows before the show
      if (audio.context && audio.context.state === "running") outputMapping();
      audio.readTimer = setTimeout(next, shortest + (longest - shortest) * Math.random());
    };
    next();
  }

  /*
   * The mapping from page time to audio time, as one pair: the sample with audio time context_time leaves the
   * audio device at page time performance_time. An instant target [ms, page clock] is then heard from the sample
   * at   when = context_time + (target - performance_time) / 1000.
   *
   * getOutputTimestamp() gives such pairs. In some browsers they scatter by the length of an audio block (the
   * audio time moves in steps), so the pair in the middle of the recent reads counts; the calibration click goes
   * the same way, which makes the venue's output trim take up whatever the browser's pairs leave out. A browser
   * that reports no pairs (both values zero) leaves only the fallback: the sample at currentTime leaves the device
   * one reported latency later.
   *
   * carried_s is the output delay the pairs contain: how far the pair's sample is behind the one the audio clock
   * is at, at the page time of the pair. A browser whose pairs are right carries about its output latency there;
   * one that only shifts both values of the pair by the same amount (Firefox) carries nothing, and the song then
   * leaves the device one output latency late unless the venue's output trim holds it. It is measured, shown and
   * logged; the mapping does not use it. Pairs the page made of the two clocks itself (a browser that is not
   * asked) carry nothing by their making; the mapping of such pairs is called "clocks", not "output_timestamp".
   */
  function middlePair(reads) {
    const pairs = reads
      .filter((read) => read.context !== null && read.performance !== null && read.context > 0 && read.performance > 0)
      .map((read) => ({
        read,
        delta: read.context - read.performance / 1000,
        carried: read.current - read.context - (read.now - read.performance) / 1000,
      }))
      .sort((a, b) => a.delta - b.delta);
    if (!pairs.length) return null;
    const middle = pairs[Math.floor(pairs.length / 2)];
    const carried = pairs.map((pair) => pair.carried).sort((a, b) => a - b);
    return {
      method: pairs.every((pair) => pair.read.clocks === true) ? "clocks" : "output_timestamp",
      context_time: middle.read.context,
      performance_time: middle.read.performance,
      reads: pairs.length,
      spread_ms: 1000 * (pairs[pairs.length - 1].delta - pairs[0].delta),
      carried_s: carried[Math.floor(carried.length / 2)],
    };
  }

  /* Whether the output timestamps leave the device's delay out although the browser reports one worth a note. */
  function timestampsWithoutLatency(mapping, outputLatency) {
    return Boolean(mapping) && mapping.method === "output_timestamp" && number(mapping.carried_s) !== null
      && number(outputLatency) !== null && outputLatency > LATENCY_WORTH_A_NOTE
      && mapping.carried_s < CARRIED_PART * outputLatency;
  }

  /* What the page says below the audio numbers about a delay the mapping leaves out: the key of the text, or
     null. Pairs of the two clocks leave the whole delay of the sound device out, whatever its size. */
  function latencyNote(mapping, outputLatency) {
    if (mapping && mapping.method === "clocks") return "audio.latency_note.clocks";
    return timestampsWithoutLatency(mapping, outputLatency) ? "audio.latency_note" : null;
  }

  /* The mapping that a set of output reads gives; latency [s] is what the browser reports as base plus output
     latency, used by the fallback only. */
  function mappingFromReads(reads, latency) {
    const middle = middlePair(reads);
    if (middle !== null && middle.reads >= OUTPUT_READS_NEEDED) return middle;
    if (!reads.length) return null;
    // currentTime moves in steps of an audio block: of several reads, the one taken right after a step is the
    // closest to the audio clock, and it has the largest difference to the page clock
    const latest = reads.reduce((a, b) => (b.current - b.now / 1000 > a.current - a.now / 1000 ? b : a));
    return {
      method: "fallback",
      context_time: latest.current - latency,
      performance_time: latest.now,
      reads: reads.length,
      spread_ms: null,
      carried_s: null,
      latency_subtracted: latency,
    };
  }

  function recentReads(maxAge) {
    const now = performance.now();
    return audio.reads.filter((read) => now - read.now <= maxAge);
  }

  function outputMapping() {
    takeOutputRead();
    const latency = (number(audio.context.baseLatency) || 0) + (audio.reportedLatency || 0);
    audio.mapping = mappingFromReads(recentReads(OUTPUT_READ_MAX_AGE_MS), latency);
    return audio.mapping;
  }

  function audioTimeAt(pageTime, mapping) {
    return mapping.context_time + (pageTime - mapping.performance_time) / 1000;
  }

  function pageTimeAt(audioTime, mapping) {
    return mapping.performance_time + (audioTime - mapping.context_time) * 1000;
  }

  // ---------------------------------------------------------------- audio: the song of a show

  function scheduleFailure(key, values) {
    // the attempt is repeated with every state: the log takes each reason once
    if (!audio.scheduleError || audio.scheduleError.key !== key) {
      logAudio({ kind: "schedule_failed", error: key, ...(values || {}) });
    }
    audio.scheduleError = { key, values: values || {} };
  }

  /*
   * Start the song so that song_position is heard at the console's target instant. The console waits for the
   * confirmation; without it, it stops every robot before the start. A page that finds the show already under way
   * with a confirmed song (it was loaded again) joins the song where it is by now.
   */
  async function scheduleSong() {
    if (audio.scheduling || !state || !state.audio) return;
    const showId = state.show.id;
    audio.scheduling = true;
    try {
      if (!audioReady()) {
        scheduleFailure("audio.error.not_ready");
        return;
      }
      try {
        await measureConsoleClock(5);
      } catch (error) {
        if (performance.now() - consoleClock.at > CLOCK_MAX_AGE_MS) {
          scheduleFailure("audio.error.clock");
          return;
        }
      }
      // the await gave the show time to change
      if (!state || !state.audio || state.show.id !== showId || !inShow() || state.audio.stop) return;
      if ((audio.song && audio.song.showId === showId) || audio.silenced === showId) return;
      const target = number(state.audio.target);
      let position = number(state.audio.song_position);
      const confirmed = state.audio.scheduled === true;
      const mapping = outputMapping();
      if (target === null || position === null || mapping === null || !audioReady()) {
        scheduleFailure("audio.error.not_ready");
        return;
      }
      const context = audio.context;
      const targetPage = toPageTime(target);
      let when = audioTimeAt(targetPage, mapping);
      const current = context.currentTime;
      let joined = false;
      if (when < current + MIN_SCHEDULE_AHEAD) {
        if (!confirmed) {
          scheduleFailure("audio.error.late", { ahead: (when - current).toFixed(2) });
          return;
        }
        const start = current + MIN_SCHEDULE_AHEAD;
        position += start - when;
        when = start;
        joined = true;
      }
      if (position < 0) {
        // the song begins after the motion: wait with its first sample
        when -= position;
        position = 0;
      }
      if (position >= audio.buffer.duration) {
        scheduleFailure("audio.error.over");
        return;
      }
      const source = context.createBufferSource();
      source.buffer = audio.buffer;
      source.connect(audio.gain);
      const song = { showId, source, when, position, joined, state: "scheduled" };
      source.onended = () => {
        if (audio.song === song) {
          song.state = "ended";
          audio.lastSong = "ended";
          logAudio({ kind: "ended", show_id: showId });
          stopStamps();
          render();
        }
      };
      source.start(when, position);
      audio.song = song;
      audio.lastSong = "scheduled";
      audio.scheduleError = null;
      const details = {
        show_id: showId,
        when,
        song_position: position,
        joined,
        scheduled_console_time: pageTimeAt(when, mapping) / 1000 + consoleClock.offset,
        target_console_time: target,
        target_performance_time: targetPage,
        mapping,
        // the output delay the timestamp pairs contain; the reported output_latency is among the latencies below
        carried_s: mapping.carried_s,
        clock: {
          offset_s: consoleClock.offset,
          rtt_ms: 1000 * consoleClock.rtt,
          step_ms: consoleClock.step,
          uncertainty_s: pageClockUncertainty(),
          age_ms: performance.now() - consoleClock.at,
        },
        current_time: current,
        lead_s: when - current,
        latency_hint: "playback",
        ...latencies(),
        buffer: {
          duration_s: audio.buffer.duration,
          sample_rate: audio.buffer.sampleRate,
          channels: audio.buffer.numberOfChannels,
        },
        venue: state.venue,
        user_agent: navigator.userAgent,
      };
      logAudio({ kind: joined ? "joined" : "scheduled", ...details });
      startStamps();
      if (!confirmed) {
        try {
          await post("/api/audio_scheduled", details);
        } catch (error) {
          // the console counts no show down with this id any more, or it is gone: its music must not play
          if (audio.song === song) stopMusic("not_confirmed");
          scheduleFailure("audio.error.console", { error: error.message });
        }
        // a STOP during the confirmation found no song to stop yet
        if (audio.silenced === showId && audio.song === song) stopMusic("stop_all");
      }
    } finally {
      audio.scheduling = false;
      render();
    }
  }

  /* The operator stopped the music of the present show: no state that is still on its way may start it again. */
  function silenceShow() {
    if (state && state.show.id) audio.silenced = state.show.id;
  }

  function stopMusic(reason) {
    const song = audio.song;
    if (!song) return;
    audio.song = null;
    audio.lastSong = "stopped";
    song.source.onended = null;
    try {
      song.source.stop();
    } catch (error) {
      // a source that never started has nothing to stop
    }
    song.source.disconnect();
    stopStamps();
    logAudio({ kind: "stopped", reason, show_id: song.showId });
  }

  /* During the song one output timestamp a second goes into the show log: they tell how far the audio clock ran
     away from the PC's clock. It is the pair in the middle of that second's reads, for the reason given at the
     mapping: a single read may be off by an audio block. */
  function startStamps() {
    if (audio.stampTimer !== null) return;
    audio.stampTimer = setInterval(() => {
      const context = audio.context;
      if (!context || !audio.song) return;
      const pair = middlePair(recentReads(TIMESTAMP_LOG_PERIOD_MS));
      logAudio({
        kind: "timestamp",
        show_id: audio.song.showId,
        context_time: pair ? pair.context_time : null,
        performance_time: pair ? pair.performance_time : null,
        reads: pair ? pair.reads : 0,
        spread_ms: pair ? pair.spread_ms : null,
        current_time: context.currentTime,
        context_state: context.state,
      });
    }, TIMESTAMP_LOG_PERIOD_MS);
  }

  function stopStamps() {
    if (audio.stampTimer !== null) clearInterval(audio.stampTimer);
    audio.stampTimer = null;
  }

  /* What the state means for the music; called with every state. */
  function followAudio() {
    if (!state.audio || !state.audio.enabled) {
      if (audio.song) stopMusic("no_music");
      return;
    }
    loadSong();
    const song = audio.song;
    if (song && (state.audio.stop || state.show.id !== song.showId)) stopMusic("show_stop");
    if (!inShow() || state.audio.stop || !controlling() || audio.silenced === state.show.id) return;
    if (audio.song && audio.song.showId === state.show.id) return;
    if (state.audio.scheduled && !audioReady()) return;
    scheduleSong();
  }

  // ---------------------------------------------------------------- venue and calibration

  const venue = { dirty: false, message: null, opened: false };
  const calibration = { running: false, next: 0, flashes: [], flashUntil: 0, count: 0, timer: null, mapping: null };

  function venueFields() {
    const trim = Number($("venue-trim").value);
    const bias = Number($("venue-bias").value);
    const valid = [trim, bias].every((value) => Number.isFinite(value) && Math.abs(value) <= 1000)
      && $("venue-trim").value !== "" && $("venue-bias").value !== "";
    return { trim: trim / 1000, bias: bias / 1000, valid, device: $("venue-device").value.trim() };
  }

  async function saveVenue(calibrated) {
    const fields = venueFields();
    if (!fields.valid) {
      venue.message = { text: t("venue.invalid"), bad: true };
      render();
      return;
    }
    try {
      await post("/api/venue", {
        output_trim: fields.trim,
        late_bias: fields.bias,
        device: fields.device || null,
        calibrated: calibrated ? true : null,
      });
      venue.dirty = false;
      venue.message = { text: t("venue.saved"), bad: false };
    } catch (error) {
      venue.message = { text: error.message, bad: true };
    }
    render();
  }

  function clickBuffer() {
    const context = audio.context;
    const length = Math.round(0.03 * context.sampleRate);
    const buffer = context.createBuffer(1, length, context.sampleRate);
    const samples = buffer.getChannelData(0);
    for (let index = 0; index < length; index += 1) {
      const time = index / context.sampleRate;
      // a short tone burst with a hard attack: easy to place against a flash
      samples[index] = 0.8 * Math.sin(2 * Math.PI * 1500 * time) * Math.exp(-time / 0.005);
    }
    return buffer;
  }

  /* Plan the clicks that are due soon. Beat k is the page time calibration.next: the field flashes then, and the
     click is sent earlier by the output trim, so that a correct trim makes it heard then. The late bias is not in
     the click: it is how much later than the motion the music is meant to be heard, and a click that carried it
     would make the operator tune it away again with the trim. The value of the field counts, so a change is
     heard with the next click. */
  function planClicks() {
    if (!calibration.running) return;
    if (!audioReady()) {
      stopCalibration();
      render();
      return;
    }
    const fields = venueFields();
    const mapping = outputMapping();
    calibration.mapping = mapping;
    for (;;) {
      const deviceTime = calibration.next - (fields.valid ? 1000 * fields.trim : 0);
      const ahead = deviceTime - performance.now();
      if (ahead > CLICK_PLAN_AHEAD_MS) break;
      if (ahead >= CLICK_MIN_AHEAD_MS && mapping !== null) {
        const source = audio.context.createBufferSource();
        source.buffer = calibration.buffer;
        source.connect(audio.gain);
        source.start(audioTimeAt(deviceTime, mapping));
        calibration.flashes.push(calibration.next);
        calibration.count += 1;
      }
      calibration.next += CLICK_PERIOD_MS;
    }
  }

  function drawFlash() {
    if (!calibration.running) {
      $("flash").classList.remove("flash-on");
      return;
    }
    const now = performance.now();
    while (calibration.flashes.length && now >= calibration.flashes[0]) {
      calibration.flashUntil = calibration.flashes.shift() + FLASH_MS;
    }
    $("flash").classList.toggle("flash-on", now < calibration.flashUntil);
    requestAnimationFrame(drawFlash);
  }

  function startCalibration() {
    if (calibration.running || !audioReady() || !IDLE_STATES.includes(showState())) return;
    calibration.running = true;
    calibration.buffer = clickBuffer();
    calibration.count = 0;
    calibration.flashes = [];
    calibration.next = Math.ceil(performance.now() / CLICK_PERIOD_MS) * CLICK_PERIOD_MS + CLICK_PERIOD_MS;
    calibration.timer = setInterval(planClicks, 100);
    logAudio({ kind: "calibration_started", ...latencies() });
    requestAnimationFrame(drawFlash);
  }

  function stopCalibration() {
    if (!calibration.running) return;
    calibration.running = false;
    clearInterval(calibration.timer);
    calibration.timer = null;
    calibration.flashes = [];
    logAudio({ kind: "calibration_stopped", clicks: calibration.count });
  }

  // ---------------------------------------------------------------- commands

  function showMessage(element, text, bad = true) {
    setText(element, text || "");
    setHidden(element, !text);
    element.classList.toggle("message-good", !bad);
  }

  /* Send one command of the operator; what the console answers to a refusal is shown as it is. */
  async function command(key, path, body, messageElement) {
    if (busy.has(key)) return null;
    busy.add(key);
    showMessage(messageElement, "");
    render();
    try {
      return await post(path, body);
    } catch (error) {
      showMessage(messageElement, error.message);
      return null;
    } finally {
      busy.delete(key);
      render();
    }
  }

  const STOP_RESULTS = ["stopped", "pending", "unconfirmed"];
  /* What the console says of a robot's stop: confirmed, no answer yet, or sent without a confirmation so far. */

  /*
   * STOP ALL: the music stops here at once, then the console is told. The console sends every robot's agent a
   * stop; its answer says which agents took it, and it goes on sending the stop to the others. Nothing in this
   * path waits for anything else of the page.
   */
  async function stopAll(origin) {
    silenceShow();
    stopMusic("stop_all");
    stopCalibration();
    for (const cancel of holds.values()) cancel();
    const panel = $("stop-result");
    const sentAt = new Date();
    panel.replaceChildren(make("p", "", t("stop.sending")));
    panel.classList.remove("stop-result-bad");
    setHidden(panel, false);
    const abort = new AbortController();
    const timer = setTimeout(() => abort.abort(), STOP_REQUEST_TIMEOUT_MS);
    let lines;
    let bad = false;
    try {
      const answer = await post("/api/stop", { reason: `page: ${origin}` }, { keepalive: true, signal: abort.signal });
      const robots = answer.robots && typeof answer.robots === "object" ? answer.robots : {};
      lines = [t("stop.answer", { time: sentAt.toLocaleTimeString() })];
      for (const [robot, result] of Object.entries(robots)) {
        // an answer the page does not know is no confirmed stop
        const known = STOP_RESULTS.includes(result) ? result : "unconfirmed";
        if (known !== "stopped") bad = true;
        lines.push(t(`stop.robot.${known}`, { robot }));
      }
      if (bad) lines.push(t("stop.unreached"));
    } catch (error) {
      bad = true;
      lines = [t("stop.failed", { error: error.message })];
    }
    clearTimeout(timer);
    const dismiss = make("button", "plain", t("stop.dismiss"));
    dismiss.type = "button";
    dismiss.addEventListener("click", () => setHidden(panel, true));
    panel.replaceChildren(...lines.map((line) => make("p", "", line)), dismiss);
    panel.classList.toggle("stop-result-bad", bad);
    render();
  }

  /*
   * A button that acts only after it was held for HOLD_MS: a touch or a click that slips onto it does nothing.
   * Letting go, leaving the button or losing the focus ends the hold. With the keyboard, Enter is held, and the
   * key's own repeats begin nothing.
   */
  function holdButton(button, action) {
    let timer = null;
    let began = 0;
    const cancel = () => {
      if (timer !== null) clearTimeout(timer);
      timer = null;
      button.classList.remove("holding");
    };
    const done = () => {
      // a timer may fire a little early: the full time must have passed
      const left = HOLD_MS - (performance.now() - began);
      if (left > 1) {
        timer = setTimeout(done, left);
        return;
      }
      cancel();
      if (!button.disabled) action();
    };
    const begin = () => {
      if (button.disabled || timer !== null) return;
      began = performance.now();
      button.classList.add("holding");
      timer = setTimeout(done, HOLD_MS);
    };
    button.addEventListener("pointerdown", (event) => {
      if (event.pointerType === "mouse" && event.button !== 0) return;
      // a finger is captured by the element it came down on, which would never see it leave: without the
      // capture the button is told when the finger slides off it
      if (button.hasPointerCapture(event.pointerId)) button.releasePointerCapture(event.pointerId);
      begin();
    });
    for (const type of ["pointerup", "pointerleave", "pointercancel", "blur"]) button.addEventListener(type, cancel);
    button.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.repeat) begin();
    });
    button.addEventListener("keyup", (event) => {
      if (event.key === "Enter") cancel();
    });
    // a long touch must not open the browser's menu over the button, and a plain click does nothing
    button.addEventListener("contextmenu", (event) => event.preventDefault());
    button.addEventListener("click", (event) => event.preventDefault());
    holds.set(button, cancel);
  }

  function setDisabled(button, disabled) {
    if (button.disabled === disabled) return;
    button.disabled = disabled;
    if (disabled && holds.has(button)) holds.get(button)();
  }

  // ---------------------------------------------------------------- rendering: header and banners

  function renderHeader() {
    const title = state ? `${state.show.name} – ${t("title")}` : t("title");
    if (document.title !== title) document.title = title;
    setText($("show-name"), state ? state.show.name : t("title"));
    const connection = $("connection");
    const live = connected();
    let key = "connection.connecting";
    if (streamRefused) key = "connection.token";
    else if (live) key = "connection.connected";
    else if (noRoom) key = "connection.pages";
    else if (state !== null) key = "connection.lost";
    setText(connection, t(key));
    connection.classList.toggle("chip-good", live);
    connection.classList.toggle("chip-bad", !live);
    const role = $("page-role");
    setHidden(role, !live);
    if (live) {
      // a page that watches says "another page controls" only when one does
      let roleKey = "page.watcher";
      if (state.page.controller) roleKey = "page.controller";
      else if (!state.operator.attached) roleKey = "page.nobody";
      setText(role, t(roleKey));
      role.classList.toggle("chip-warn", !state.page.controller);
    }
    const uncertainty = pageClockUncertainty();
    setText(
      $("console-clock"),
      uncertainty === null ? t("clock.unknown") : t("clock.page", { uncertainty: milliseconds(uncertainty) }),
    );
    // what is on the page is old from the moment the console falls silent: said across the whole width, next to
    // the STOP, which stays as it is
    const lost = state !== null && !live;
    const alert = $("stream-lost");
    setHidden(alert, !lost);
    if (lost) setText(alert, t("connection.alert", { time: stateWall ? stateWall.toLocaleTimeString() : t("none") }));
    const panel = $("fatal");
    setHidden(panel, fatalMessage === null);
    if (fatalMessage !== null) setText(panel, t(fatalMessage.key, fatalMessage.values));
    document.body.dataset.showState = showState();
    document.body.dataset.connected = String(live);
  }

  /* Banners that say a robot may not have stopped: drawn as an alarm, not as a hint. */
  const ALARM_BANNERS = ["stop_unconfirmed", "stop_reopened"];

  /* Whether a robot's open stop is one that was opened again: its agent answered the stop and still reports the
     dance process. The console says which by the wording of the robot's problem. */
  function stopReopened(robot) {
    return Array.isArray(robot.problems)
      && robot.problems.some((problem) => consoleText(shown(problem, 300)).keys.includes(STOP_OPEN_AGAIN));
  }

  /*
   * The console names every robot with an open stop in one banner. Two different things stand behind it: an
   * agent that has not answered its stop (the stop may not have arrived), and an agent that answered and still
   * reports the dance process (it arrived and did not end the dance). The operator is told each in its own
   * banner, with the robots it holds for.
   */
  function bannerParts(banner) {
    if (banner.kind !== "stop_unconfirmed" || !Array.isArray(banner.robots)) return [banner];
    const again = (name) => state.robots.some((robot) => robot.name === name && stopReopened(robot));
    const reopened = banner.robots.filter(again);
    if (!reopened.length) return [banner];
    const unanswered = banner.robots.filter((name) => !reopened.includes(name));
    const parts = unanswered.length ? [{ ...banner, robots: unanswered }] : [];
    parts.push({ ...banner, kind: "stop_reopened", robots: reopened });
    return parts;
  }

  function bannerText(banner) {
    const robots = Array.isArray(banner.robots) ? banner.robots.join(", ") : "";
    const key = `banner.${banner.kind}`;
    if (!Object.prototype.hasOwnProperty.call(STRINGS.en, key)) return shown(banner.text, 400);
    // how long each robot's motion is, from what its agent reports
    const durations = state.robots
      .filter((robot) => robot.status && typeof robot.status === "object")
      .map((robot) => {
        const config = robot.status.config && typeof robot.status.config === "object" ? robot.status.config : {};
        return `${robot.name}: ${fixed(config.motion_duration_s, 1)} s`;
      });
    return t(key, {
      robots,
      gate: milliseconds(state.show.max_clock_uncertainty),
      pages: shown(state.page.pages, 10),
      limit: shown(state.page.limit, 10),
      text: shown(banner.text, 400),
      details: durations.join(", "),
    });
  }

  function renderBanners() {
    const banners = [];
    if (state) {
      // "another page controls the show" is only said when one does: a page that was loaded again too late finds
      // the place free, and has to be told that loading it once more takes it. A page that controls says
      // neither, whatever the state says of the operator: the console may have given it the place after it
      // had asked the conductor.
      if (connected() && !state.page.controller) {
        banners.push({ text: t(state.operator.attached ? "banner.watcher" : "banner.detached"), alarm: false });
      }
      if (silencedAt !== null) {
        const values = { limit: shown(state.page.silence_limit, 10), time: silencedAt.toLocaleTimeString() };
        banners.push({ text: t("banner.silenced", values), alarm: false });
      }
      for (const banner of state.show.banners.flatMap(bannerParts)) {
        banners.push({ text: bannerText(banner), alarm: ALARM_BANNERS.includes(banner.kind) });
      }
      // only the page that controls the show loses something by a reload; the last role this page was told
      // counts, also while the console is silent, which is when a reload suggests itself
      if (!tabStorageWorks && state.page.controller) banners.push({ text: t("banner.no_tab_storage"), alarm: false });
      if (venue.dirty && state.audio) banners.push({ text: t("banner.venue_dirty"), alarm: false });
    }
    const list = $("banners");
    const mark = (alarm, text) => `${alarm ? "!" : " "}${text}`;
    const alarmed = (item) => item.classList.contains("banner-alarm");
    const present = Array.from(list.children, (item) => mark(alarmed(item), item.textContent));
    const wanted = banners.map((banner) => mark(banner.alarm, banner.text));
    if (present.length === wanted.length && present.every((line, index) => line === wanted[index])) return;
    list.replaceChildren(
      ...banners.map((banner) => make("p", banner.alarm ? "banner banner-alarm" : "banner", banner.text)),
    );
  }

  // ---------------------------------------------------------------- rendering: music

  function mappingText(mapping) {
    if (!mapping) return t("audio.mapping.none");
    if (mapping.method === "fallback") return t("audio.mapping.fallback");
    return t(`audio.mapping.${mapping.method}`, { spread: `${mapping.spread_ms.toFixed(1)} ms` });
  }

  function songText() {
    const buffer = audio.buffer;
    return buffer
      ? { duration: minutes(buffer.duration), rate: buffer.sampleRate, channels: buffer.numberOfChannels }
      : {};
  }

  function renderAudio() {
    const step = $("audio-step");
    const wanted = Boolean(state && state.audio && state.audio.enabled);
    setHidden(step, !wanted);
    if (!wanted) {
      step.dataset.audio = "none";
      return;
    }
    setText(
      $("audio-file"),
      t("audio.file", { file: shown(state.audio.file), position: `${fixed(state.audio.song_time, 2)} s` }),
    );
    const context = audio.context;
    const song = audio.song;
    if (song && song.state === "scheduled" && context.currentTime >= song.when) {
      song.state = "playing";
      audio.lastSong = "playing";
    }
    let mode = audio.load;
    if (audio.load === "decoded" && audio.re_enable) mode = "re_enable";
    else if (audio.load === "decoded" && audioReady()) mode = "enabled";
    step.dataset.audio = mode;
    step.dataset.music = song ? song.state : audio.lastSong;

    let status = t(`audio.${audio.load}`, { ...songText(), error: audio.loadError });
    if (mode === "enabled") status = t("audio.enabled", songText());
    if (song && song.state === "scheduled") {
      status = t("audio.scheduled", { seconds: Math.max(0, song.when - context.currentTime).toFixed(1) });
    } else if (song && song.state === "playing") {
      const position = song.position + (context.currentTime - song.when);
      status = t("audio.playing", { position: minutes(position), duration: minutes(audio.buffer.duration) });
    } else if (audio.lastSong === "ended" || audio.lastSong === "stopped") {
      status = `${t(`audio.${audio.lastSong}`)} ${status}`;
    }
    setText($("audio-status"), status);

    const values = latencies();
    setText(
      $("audio-numbers"),
      context
        ? t("audio.numbers", {
            rate: values.sample_rate,
            base: milliseconds(values.base_latency),
            output: milliseconds(values.output_latency),
            mapping: mappingText(audio.mapping),
          })
        : "",
    );

    const note = latencyNote(audio.mapping, values.output_latency);
    setText($("audio-note"), note ? t(note, { output: milliseconds(values.output_latency) }) : "");
    setHidden($("audio-note"), !$("audio-note").textContent);

    let warning = "";
    if (audio.scheduleError && inShow() && !song) {
      warning = t("audio.schedule_failed", { error: t(audio.scheduleError.key, audio.scheduleError.values) });
    } else if (inShow() && controlling() && state.audio.scheduled && !state.audio.stop && !song && !audioReady()
      && audio.silenced !== state.show.id) {
      // a page that was loaded again during the show: its audio needs the operator's press before it may sound
      warning = t("audio.join");
    } else if (audio.re_enable && song) {
      warning = t("audio.re_enable.show");
    } else if (audio.re_enable) {
      warning = t(`audio.re_enable.${audio.re_enable.reason}`, { state: audio.re_enable.state || "" });
    } else if (audioReady() && audio.mapping && audio.mapping.method === "fallback"
      && audio.mapping.reads >= 2 * OUTPUT_READS_NEEDED) {
      // right after Enable audio there are too few reads for anything else: that is no reason for a warning
      warning = t("audio.mapping.fallback");
    }
    showMessage($("audio-warning"), warning);

    const enable = $("audio-enable");
    setText(enable, t(audio.re_enable ? "audio.enable_again" : "audio.enable"));
    setDisabled(enable, audio.load !== "decoded" || (audioReady() && !audio.re_enable));
    setHidden($("music-stop"), !song);
    renderVenue();
  }

  function renderVenue() {
    const stored = state.venue;
    const trimField = $("venue-trim");
    const biasField = $("venue-bias");
    const deviceField = $("venue-device");
    if (!venue.dirty) {
      const values = [
        [trimField, String(Math.round(1e6 * (number(stored.output_trim) || 0)) / 1000)],
        [biasField, String(Math.round(1e6 * (number(stored.late_bias) || 0)) / 1000)],
        [deviceField, typeof stored.device === "string" ? stored.device : ""],
      ];
      for (const [field, value] of values) {
        if (document.activeElement !== field && field.value !== value) field.value = value;
      }
    }
    const texts = { trim: milliseconds(stored.output_trim), bias: milliseconds(stored.late_bias) };
    let status = t("venue.stored_uncalibrated", texts);
    if (typeof stored.calibrated === "string") {
      const device = typeof stored.device === "string" && stored.device ? `, ${stored.device}` : "";
      status = t("venue.stored", { ...texts, when: stored.calibrated, device });
    }
    if (stored.error) status = shown(stored.error, 400);
    setText($("venue-status"), status);
    const uncalibrated = typeof stored.calibrated !== "string" || Boolean(stored.error);
    $("venue-status").classList.toggle("warning", uncalibrated);
    if (!venue.opened) {
      // a venue that is calibrated needs no room on the page; the fields stay one click away
      venue.opened = true;
      $("venue").open = uncalibrated;
    }

    const idle = IDLE_STATES.includes(showState()) && controlling();
    for (const field of [trimField, biasField, deviceField]) field.disabled = !idle;
    for (const nudge of document.querySelectorAll(".nudge")) nudge.disabled = !idle;
    setDisabled($("venue-save"), !idle || busy.has("venue"));
    setDisabled($("venue-save-calibrated"), !idle || busy.has("venue"));
    setHidden($("venue-revert"), !venue.dirty);
    showMessage($("venue-message"), venue.message ? venue.message.text : "", !venue.message || venue.message.bad);

    if (calibration.running && !idle) stopCalibration();
    const toggle = $("calibration-toggle");
    setText(toggle, t(calibration.running ? "calibration.stop" : "calibration.start"));
    setDisabled(toggle, !calibration.running && !(idle && audioReady()));
    toggle.setAttribute("aria-pressed", String(calibration.running));
    setHidden($("calibration"), !calibration.running);
    if (calibration.running) {
      const fields = venueFields();
      setText(
        $("calibration-status"),
        t("calibration.status", {
          count: calibration.count,
          trim: milliseconds(fields.trim, 0),
          mapping: mappingText(calibration.mapping),
        }),
      );
    }
  }

  // ---------------------------------------------------------------- rendering: robots

  const cards = new Map();

  function fact(list, key, className) {
    const row = make("div", "fact");
    const term = make("dt", "", t(key));
    term.dataset.i18n = key;
    const value = make("dd", className);
    row.append(term, value);
    list.append(row);
    return value;
  }

  function tick(container, key) {
    const label = make("label", "tick");
    const box = make("input");
    box.type = "checkbox";
    const text = make("span", "", t(key));
    text.dataset.i18n = key;
    label.append(box, text);
    container.append(label);
    box.addEventListener("change", render);
    // Space is the stop key on this page, so Enter ticks
    box.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !box.disabled) {
        box.checked = !box.checked;
        render();
      }
    });
    return box;
  }

  function createCard(name) {
    const root = make("article", "robot");
    root.dataset.robot = name;
    const head = make("header", "robot-head");
    const title = make("h3", "robot-name", name);
    const agent = make("span", "quiet robot-agent");
    const chip = make("span", "chip robot-state");
    head.append(title, agent, chip);
    const hint = make("p", "robot-hint");
    hint.setAttribute("role", "status");
    const facts = make("dl", "facts");
    const card = {
      root,
      agent,
      chip,
      hint,
      hardware: fact(facts, "robot.hardware", "f-hardware"),
      bundle: fact(facts, "robot.bundle", "f-bundle"),
      run: fact(facts, "robot.run", "f-run"),
      clock: fact(facts, "robot.clock", "f-clock"),
      link: fact(facts, "robot.link", "f-link"),
      result: fact(facts, "robot.result", "f-result"),
      problems: make("ul", "problems"),
      stop: make("p", "robot-stop"),
      question: make("p", "question"),
      message: make("p", "message"),
    };
    card.stop.hidden = true;
    card.stop.setAttribute("role", "alert");
    card.question.hidden = true;
    card.message.hidden = true;
    card.message.setAttribute("role", "alert");
    const ticks = make("div", "ticks");
    card.tickView = tick(ticks, "robot.tick.view");
    card.tickMark = tick(ticks, "robot.tick.mark");
    const buttons = make("div", "robot-buttons");
    card.check = make("button", "plain robot-check", t("robot.check"));
    card.check.type = "button";
    card.check.dataset.i18n = "robot.check";
    card.prepare = make("button", "hold hold-prepare robot-prepare");
    card.prepare.type = "button";
    const prepareLabel = make("span", "hold-label", t("robot.prepare"));
    prepareLabel.dataset.i18n = "robot.prepare";
    const prepareHint = make("span", "hold-hint", t("hold.hint"));
    prepareHint.dataset.i18n = "hold.hint";
    card.prepare.append(prepareLabel, prepareHint);
    card.cancel = make("button", "plain robot-cancel", t("robot.cancel"));
    card.cancel.type = "button";
    card.cancel.dataset.i18n = "robot.cancel";
    buttons.append(card.check, card.prepare, card.cancel);
    root.append(head, hint, card.stop, card.problems, card.question, facts, ticks, buttons, card.message);

    card.check.addEventListener("click", () => {
      command(`check:${name}`, "/api/check", { robot: name }, card.message);
    });
    card.cancel.addEventListener("click", () => {
      command(`cancel:${name}`, "/api/cancel", { robot: name }, card.message);
    });
    holdButton(card.prepare, async () => {
      // the two ticks are the operator's statement for this one Prepare
      const confirmed = card.tickView.checked && card.tickMark.checked;
      card.tickView.checked = false;
      card.tickMark.checked = false;
      if (confirmed) await command(`prepare:${name}`, "/api/prepare", { robot: name, confirmed: true }, card.message);
      else render();
    });
    return card;
  }

  function resultLines(result) {
    if (!result || typeof result !== "object") return [t("robot.result.none")];
    const schedule = result.schedule && typeof result.schedule === "object" ? result.schedule : {};
    const summary = result.summary && typeof result.summary === "object" ? result.summary : {};
    const slip = number(summary.schedule_slip_ms_max);
    const lines = [
      t("robot.result.value", {
        outcome: shown(result.outcome, 40),
        reason: result.reason ? ` (${shown(result.reason, 200)})` : "",
        step0: milliseconds(schedule.step0_delay_s, 2),
        first: milliseconds(schedule.first_command_delay_s, 2),
        slip: slip === null ? t("none") : `${slip.toFixed(1)} ms`,
        displacement: displacementText(result.last_odometry),
      }),
    ];
    const joint = result.hottest_joint && typeof result.hottest_joint === "object" ? result.hottest_joint : null;
    const voltage = result.battery_voltage;
    const battery = voltage && typeof voltage === "object" ? voltage : null;
    if (joint || battery) {
      lines.push(
        t("robot.result.health", {
          joint: joint ? shown(joint.name, 40) : t("none"),
          temperature: joint ? fixed(joint.temperature, 0) : t("none"),
          low: battery ? fixed(battery.min, 1) : t("none"),
          high: battery ? fixed(battery.max, 1) : t("none"),
        }),
      );
    }
    if (result.message) lines.push(t("robot.result.warning", { text: shown(result.message, 300) }));
    const lost = result.parameters_not_restored;
    if (lost && !(Array.isArray(lost) && lost.length === 0)) {
      lines.push(t("robot.result.warning", { text: t("robot.not_restored", { list: shown(lost, 200) }) }));
    }
    return lines;
  }

  function displacementText(odometry) {
    if (!Array.isArray(odometry) || odometry.length < 3 || odometry.some((value) => number(value) === null)) {
      return t("none");
    }
    const [x, y, yaw] = odometry;
    return `${Math.hypot(x, y).toFixed(3)} m, ${((180 * yaw) / Math.PI).toFixed(1).replace("-", "−")}°`;
  }

  function renderRobot(robot) {
    let card = cards.get(robot.name);
    if (!card) {
      card = createCard(robot.name);
      cards.set(robot.name, card);
      $("robots").append(card.root);
    }
    const status = robot.status && typeof robot.status === "object" ? robot.status : {};
    const config = status.config && typeof status.config === "object" ? status.config : {};
    const agentState = robot.online ? robot.state : null;
    const live = connected();
    card.root.dataset.state = agentState || "OFFLINE";
    card.root.dataset.ready = String(robot.ready === true);
    setText(card.agent, robot.agent);
    // an agent that answers every request with a refusal is there: "no answer" would send the operator to the
    // network instead of to the name and the key file
    const refuses = robot.problems.some((problem) => consoleText(shown(problem, 300)).keys.includes(NOT_THIS_ROBOT));
    const offline = t(refuses ? "robot.refuses" : "robot.offline");
    setText(card.chip, agentState || offline);
    card.chip.className = `chip robot-state state-${agentState || "OFFLINE"}`;

    let hint = offline;
    if (robot.ready) hint = `✓ ${t("robot.ready")}`;
    else if (agentState) hint = t(`robot.state.hint.${agentState}`);
    if (agentState === "READY" && number(status.ready_remaining) !== null) {
      hint += ` – ${t("robot.ready_remaining", { seconds: fixed(status.ready_remaining, 0) })}`;
    }
    // without the console the card is a memory, and says so in words as well as by its look
    setText(card.hint, live ? hint : t("stale.value", { text: hint }));
    card.hint.classList.toggle("good", live && robot.ready === true);

    // a stop that is not confirmed: the robot may still move, and nothing on the card is as important
    const stop = robot.stop && typeof robot.stop === "object" ? robot.stop : null;
    const stopResult = stop && stop.result === "pending" ? "pending" : "unconfirmed";
    card.root.dataset.stop = stop ? stopResult : "none";
    setHidden(card.stop, !stop);
    if (stop) {
      // a stop that was opened again is closed by another thing than one nobody answered, and the card says which
      const stopText = stopResult === "unconfirmed" && stopReopened(robot) ? "reopened" : stopResult;
      setText(
        card.stop,
        t(`robot.stop.${stopText}`, {
          attempts: shown(stop.attempts, 10),
          seconds: number(stop.since) === null ? t("none") : fixed(Math.max(0, state.time - stop.since), 0),
          detail: stop.detail ? consoleText(shown(stop.detail, 300)).text : t("robot.link.none"),
        }),
      );
    }
    const problems = [];
    for (const problem of robot.problems) {
      const known = consoleText(shown(problem, 300));
      // the stop's own block above says it, with the count and the reason
      if (stop && (known.keys.includes(STOP_NOT_CONFIRMED) || known.keys.includes(STOP_OPEN_AGAIN))) continue;
      problems.push({ text: `✗ ${known.text}`, loud: loudText(known.keys) });
    }
    setProblems(card.problems, problems);
    const question = robot.online && status.question && typeof status.question === "object" ? status.question : null;
    setHidden(card.question, !question);
    if (question) setText(card.question, t("robot.question", { text: shown(question.text, 500) }));

    const expected = robot.expected.model_version || t("robot.hardware.any");
    setText(
      card.hardware,
      t("robot.hardware.value", { reported: shown(config.model_version, 40), expected }),
    );
    const sha = typeof config.contract_sha256 === "string" ? `${config.contract_sha256.slice(0, 12)}…` : t("none");
    setText(card.bundle, t("robot.bundle.value", { bundle: shown(config.bundle, 120), sha }));
    const stage = Array.isArray(config.stage_half_size) ? config.stage_half_size : [];
    let run = t("robot.run.value", {
      mode: shown(config.mode, 40),
      speed: shown(config.speed_scale, 10),
      x: fixed(stage[0], 1),
      y: fixed(stage[1], 1),
      duration: fixed(config.motion_duration_s, 1),
      start: fixed(config.start_time, 1),
    });
    if (status.enable_motion === false) run = `${t("robot.run.dry")} – ${run}`;
    setText(card.run, robot.status ? run : t("none"));
    setText(
      card.clock,
      robot.clock
        ? t("robot.clock.value", {
            offset: fixed(robot.clock.offset, 4),
            uncertainty: milliseconds(robot.clock.uncertainty, 2),
            rtt: milliseconds(robot.clock.rtt, 2),
            age: fixed(robot.clock.age, 0),
          })
        : t("robot.clock.none"),
    );
    card.clock.classList.toggle("warning", Boolean(robot.clock && robot.clock.within_gate === false));
    let link = t("robot.link.stale");
    if (live && robot.status) {
      link = t("robot.link.value", { age: fixed(robot.status_age, 1), heartbeat: fixed(status.heartbeat_age, 1) });
    } else if (live) {
      const error = robot.error ? ` (${consoleText(shown(robot.error, 200)).text})` : "";
      link = `${refuses ? offline : t("robot.link.none")}${error}`;
    }
    setText(card.link, link);
    card.link.classList.toggle("warning", !robot.online || !live);
    const lines = resultLines(robot.result);
    const present = Array.from(card.result.children, (item) => item.textContent);
    if (present.length !== lines.length || present.some((line, index) => line !== lines[index])) {
      card.result.replaceChildren(...lines.map((line) => make("span", "line", line)));
    }

    const idle = IDLE_STATES.includes(showState()) && controlling();
    const free = robot.online && FREE_AGENT_STATES.includes(agentState);
    if (robot.online && !free) {
      // a Prepare was carried out: the next one needs the statements anew
      card.tickView.checked = false;
      card.tickMark.checked = false;
    }
    const ticked = card.tickView.checked && card.tickMark.checked;
    for (const box of [card.tickView, card.tickMark]) {
      box.disabled = !(idle && free);
      box.parentElement.classList.toggle("tick-off", box.disabled);
    }
    setDisabled(card.check, !(idle && free) || busy.has(`check:${robot.name}`));
    setDisabled(card.prepare, !(idle && free && ticked) || busy.has(`prepare:${robot.name}`));
    const cancellable = robot.online && (agentState === "READY" || agentState === "ARMED") && !inShow();
    setDisabled(card.cancel, !(controlling() && cancellable) || busy.has(`cancel:${robot.name}`));
  }

  // ---------------------------------------------------------------- rendering: show, results, log

  function audioNeed() {
    if (!state.audio || !state.audio.enabled) return null;
    if (audio.load !== "decoded") {
      return audio.load === "error" ? t("audio.error", { error: audio.loadError }) : t("audio.need.loading");
    }
    if (!audioReady()) return t("audio.need.enable");
    return clockNeed();
  }

  /* Why the page's knowledge of the console's clock does not do for a show with music, or null. The music is
     timed with it, so it is held to the gate the robots' clocks are held to. It keeps the show from being armed;
     after GO nothing is refused because of it, for then the console would stop robots that could have danced. */
  function clockNeed() {
    const uncertainty = pageClockUncertainty();
    if (uncertainty === null) return t("audio.need.clock_unknown");
    const gate = number(state.show.max_clock_uncertainty);
    if (gate === null || uncertainty <= gate) return null;
    return t("audio.need.clock", {
      uncertainty: milliseconds(uncertainty),
      rtt: milliseconds(consoleClock.rtt, 2),
      step: `${fixed(consoleClock.step, 2)} ms`,
      gate: milliseconds(gate),
    });
  }

  /* The list of the show's problems is bounded in height, so that Arm and GO stay on the screen. A line under it
     says when lines are below its edge: not every platform draws a scroll bar. */
  function renderMoreProblems() {
    const list = $("show-problems");
    setHidden($("show-problems-more"), list.scrollHeight - list.clientHeight - list.scrollTop <= 1);
  }

  function renderShow() {
    const show = state.show;
    const current = show.state;
    const stateName = $("show-state");
    setText(stateName, current);
    stateName.className = `state-name show-${current}`;

    const now = consoleNow();
    let hint = t(`show.hint.${current}`, {
      lead: fixed(show.lead_time, 0),
      seconds: now !== null && show.armed_until !== null ? Math.max(0, show.armed_until - now).toFixed(0) : "–",
      outcome: shown(show.outcome, 40),
    });
    if (current === "FINISHED" && !show.outcome) hint = t("show.hint.FINISHED.none");
    setText($("show-hint"), connected() ? hint : t("stale.value", { text: hint }));

    const problems = show.problems.map((problem) => {
      const known = consoleText(shown(problem, 400));
      return { text: `✗ ${known.text}`, loud: loudText(known.keys) };
    });
    if (current === "SETUP") {
      for (const robot of state.robots) {
        if (robot.ready) continue;
        let reason = robot.online ? t(`robot.state.hint.${robot.state}`) : t("robot.offline");
        let loud = false;
        if (robot.problems.length) {
          const known = robot.problems.map((problem) => consoleText(shown(problem, 300), { short: true }));
          reason = known.map((entry) => entry.text).join("; ");
          loud = known.some((entry) => loudText(entry.keys));
        }
        problems.push({ text: `✗ ${t("show.robot_not_ready", { robot: robot.name, reason })}`, loud });
      }
    }
    const need = audioNeed();
    if (need && (current === "SETUP" || current === "READY" || current === "ARMED")) {
      problems.push({ text: `✗ ${t("audio.need", { reason: need })}`, loud: false });
    }
    setProblems($("show-problems"), problems);
    renderMoreProblems();

    const mayStart = controlling() && !need;
    setDisabled($("arm"), !(mayStart && current === "READY") || busy.has("arm"));
    setDisabled($("go"), !(mayStart && current === "ARMED") || busy.has("go"));
    // taking an arm back is never wrong: the console sends it to every agent in every state
    setDisabled($("disarm"), !controlling() || busy.has("disarm"));

    const stop = show.stop;
    const lastStop = $("last-stop");
    setHidden(lastStop, !stop);
    if (stop) {
      const robots = stop.robots && typeof stop.robots === "object" ? Object.entries(stop.robots) : [];
      const parts = robots.map(([robot, entry]) => {
        const result = entry && STOP_RESULTS.includes(entry.result) ? entry.result : "unconfirmed";
        return t(`show.stop.${result}`, {
          robot,
          attempts: entry ? shown(entry.attempts, 10) : t("none"),
          detail: entry && entry.detail ? consoleText(shown(entry.detail, 200)).text : t("robot.link.none"),
        });
      });
      lastStop.classList.toggle("warning", robots.some(([, entry]) => !entry || entry.result !== "stopped"));
      setText(
        lastStop,
        t("show.last_stop", {
          seconds: fixed(state.time - stop.time, 0),
          cause: shown(stop.cause, 40),
          text: stop.text ? `: ${shown(stop.text, 200)}` : "",
          robots: parts.join(", "),
        }),
      );
    }
  }

  function renderClock() {
    const element = $("clock");
    const note = $("clock-note");
    const show = state ? state.show : null;
    let time = null;
    const live = connected();
    if (show && inShow() && show.t0 !== null) {
      // without the console the clock stands at the last moment it was heard: a clock that ran on would show a
      // show that nobody can vouch for. Without a measured clock the console's own reading of that moment.
      const read = live ? performance.now() : stateAt;
      time = consoleClock.offset !== null ? read / 1000 + consoleClock.offset - show.t0 : show.show_time;
    }
    element.dataset.stale = String(time !== null && !live);
    if (time === null) {
      setText(element, "T−--.-");
      setText(note, show ? t("show.clock.idle") : "");
      element.dataset.sign = "";
      return;
    }
    const magnitude = Math.abs(time);
    const text = magnitude >= 60
      ? `${Math.floor(magnitude / 60)}:${(magnitude % 60).toFixed(1).padStart(4, "0")}`
      : magnitude.toFixed(1).padStart(4, "0");
    setText(element, `T${time < 0 ? "−" : "+"}${text}`);
    element.dataset.sign = time < 0 ? "before" : "after";
    setText(note, live ? t(time < 0 ? "show.clock.before" : "show.clock.after") : t("show.clock.stale"));
  }

  function renderResult() {
    const sync = state.sync;
    const step = $("result-step");
    const visible = Boolean(sync && typeof sync === "object" && !inShow());
    setHidden(step, !visible);
    if (!visible) return;
    setText(
      $("result-outcome"),
      t("result.summary", { outcome: shown(sync.outcome, 40) }) + (sync.complete ? "" : t("result.partial")),
    );
    const rows = [];
    for (const [name, row] of Object.entries(sync.robots || {})) {
      const outcome = row.lost ? t("result.lost") : shown(row.outcome, 40);
      const drift = number(row.clock_drift_s) === null
        ? t("none")
        : `${signedMilliseconds(row.clock_drift_s)} (±${milliseconds(row.clock_uncertainty_s, 2)})`;
      rows.push([
        name,
        row.reason ? `${outcome} – ${shown(row.reason, 200)}` : outcome,
        milliseconds(row.step0_delay_s, 2),
        milliseconds(row.first_command_delay_s, 2),
        milliseconds(row.max_slip_s, 1),
        drift,
        displacementText(row.last_odometry),
      ]);
    }
    const body = $("sync-rows");
    const present = Array.from(body.rows, (row) => Array.from(row.cells, (cell) => cell.textContent).join("\u0001"));
    const wanted = rows.map((cells) => cells.join("\u0001"));
    if (present.length !== wanted.length || present.some((line, index) => line !== wanted[index])) {
      body.replaceChildren(
        ...rows.map((cells) => {
          const row = make("tr");
          row.dataset.robot = cells[0];
          cells.forEach((cell, index) => {
            const element = make(index === 0 ? "th" : "td", "", cell);
            if (index === 0) element.scope = "row";
            row.append(element);
          });
          return row;
        }),
      );
    }
    const music = sync.audio;
    const audioLine = $("result-audio");
    setHidden(audioLine, !music);
    if (music) {
      let line = t("result.audio.none");
      if (number(music.scheduled_minus_target_s) !== null) {
        const schedule = t("result.audio", {
          target: signedMilliseconds(music.scheduled_minus_target_s),
          t0: signedMilliseconds(music.scheduled_minus_t0_s),
          drift: signedMilliseconds(music.clock_drift_s),
          span: fixed(music.clock_drift_span_s, 0),
          pairs: shown(music.timestamp_pairs, 10),
        });
        const delay = number(music.output_latency_s) === null
          ? t("result.audio.unknown")
          : t("result.audio.carried", {
              carried: milliseconds(music.carried_s),
              output: milliseconds(music.output_latency_s),
            });
        line = `${schedule} ${delay}`;
      }
      setText(audioLine, line);
    }
    const show = state.show;
    setText(
      $("result-log"),
      show.log_error
        ? t("result.log_error", { error: show.log_error })
        : show.log
          ? t("result.log", { path: show.log })
          : "",
    );
  }

  const logTimes = new Map();

  function renderLog() {
    const lines = state.log.map((entry) => {
      // the wall time of a line is worked out once, so the line does not flicker between two seconds
      if (!logTimes.has(entry.time)) {
        const wall = new Date(Date.now() - 1000 * (state.time - entry.time));
        logTimes.set(entry.time, wall.toLocaleTimeString());
      }
      return `${logTimes.get(entry.time)}  ${entry.text}`;
    });
    if (logTimes.size > 500) {
      const kept = new Set(state.log.map((entry) => entry.time));
      for (const key of logTimes.keys()) if (!kept.has(key)) logTimes.delete(key);
    }
    setList($("log"), lines);
  }

  let announced = "";

  function announce() {
    const text = `${state.show.name}: ${state.show.state}`;
    if (text !== announced) {
      announced = text;
      setText($("announcer"), text);
    }
  }

  function render() {
    renderHeader();
    if (state === null) return;
    renderBanners();
    renderAudio();
    for (const robot of state.robots) renderRobot(robot);
    renderShow();
    renderClock();
    renderResult();
    renderLog();
    announce();
  }

  // ---------------------------------------------------------------- language

  function applyLanguage(chosen) {
    language = Object.prototype.hasOwnProperty.call(STRINGS, chosen) ? chosen : "en";
    document.documentElement.lang = language;
    for (const element of document.querySelectorAll("[data-i18n]")) setText(element, t(element.dataset.i18n));
    for (const button of document.querySelectorAll(".language")) {
      button.setAttribute("aria-pressed", String(button.dataset.language === language));
    }
    render();
  }

  function initialLanguage() {
    try {
      const stored = localStorage.getItem(LANGUAGE_KEY);
      if (stored && Object.prototype.hasOwnProperty.call(STRINGS, stored)) return stored;
    } catch (error) {
      // a browser that keeps nothing for this page: the browser's language decides
    }
    return (navigator.language || "en").toLowerCase().startsWith("ko") ? "ko" : "en";
  }

  // ---------------------------------------------------------------- the event stream

  let stream = null;

  let streamOpenedAt = -Infinity;
  let streamDownSince = null;
  /* Page clock when the browser gave the stream up [ms]; null from the next state on. */
  let streamTimer = null;

  let fatalMessage = null;
  /* What keeps the page from working at all: {key, values}; drawn by renderHeader, in the chosen language. */

  function fatal(key, values) {
    fatalMessage = key ? { key, values: values || {} } : null;
  }

  /* Open the event stream. The page names the same id with every stream of this page load: the console knows it
     by that, and keeps the place of a page whose stream broke and came back. Until its first state it also
     names the page load it follows in its tab. */
  function openStream() {
    if (stream) stream.close();
    streamOpenedAt = performance.now();
    const follows = namesFollowedPage ? `&previous=${followedPage}` : "";
    stream = new EventSource(`/api/events?token=${encodeURIComponent(token)}&client=${pageId}${follows}`);
    stream.addEventListener("state", (event) => {
      let next;
      try {
        next = JSON.parse(event.data);
      } catch (error) {
        return;
      }
      state = next;
      stateAt = performance.now();
      stateWall = new Date();
      streamRefused = false;
      streamDownSince = null;
      noRoom = null;
      // the page is in: a stream it opens after a break is not the stream of a page that was just loaded again
      namesFollowedPage = false;
      rememberPage();
      if (state.page && state.page.silenced === true) noteSilence();
      fatal(null);
      followAudio();
      render();
    });
    stream.addEventListener("refused", () => {
      // another page took the last place while this stream began. The browser would open the ended stream
      // again at its own pace and say nothing until then: the page gives it up and asks as after a refusal.
      stream.close();
      streamGivenUp();
    });
    stream.onerror = () => {
      render();
      // the browser gave up: the console answered with a refusal, or is gone
      if (stream.readyState === EventSource.CLOSED) streamGivenUp();
    };
  }

  function streamGivenUp() {
    if (streamDownSince === null) streamDownSince = performance.now();
    askForStream();
  }

  function retryStream(action, delay) {
    if (streamTimer !== null) clearTimeout(streamTimer);
    streamTimer = setTimeout(() => {
      streamTimer = null;
      action();
    }, delay);
  }

  /*
   * A stream the browser gave up cannot say why. One short request tells: the token is refused, the console lets
   * no further page in (it limits them, so that a browser always has a connection left for STOP ALL), or
   * nothing is in the way. Without room the page keeps asking with such requests, which hold no connection, and
   * opens its stream when there is room.
   */
  async function askForStream() {
    let room = true;
    let gone = false;
    try {
      const response = await fetch(`/api/pages?client=${pageId}`, {
        headers: { [TOKEN_HEADER]: token },
        cache: "no-store",
      });
      if (response.status === 401 || response.status === 403) {
        streamRefused = true;
        noRoom = null;
        fatal("fatal.refused");
      } else if (response.ok) {
        const answer = await response.json();
        room = answer.room !== false;
        noRoom = room ? null : { pages: number(answer.pages), limit: number(answer.limit) };
        if (noRoom) fatal("fatal.pages", { limit: shown(noRoom.limit, 10) });
        else if (fatalMessage && fatalMessage.key === "fatal.pages") fatal(null);
      }
    } catch (error) {
      gone = true;
    }
    render();
    const fresh = performance.now() - streamDownSince < STREAM_RETRY_FAST_FOR_MS;
    const pace = fresh ? STREAM_RETRY_FAST_MS : STREAM_RETRY_MS;
    if (!room) {
      retryStream(askForStream, pace);
    } else if (gone || streamRefused) {
      retryStream(openStream, STREAM_RETRY_MS);
    } else {
      // room, and yet the last stream was given up: the next one is not opened faster than the pace
      retryStream(openStream, Math.max(0, streamOpenedAt + pace - performance.now()));
    }
  }

  // ---------------------------------------------------------------- start

  function start() {
    applyLanguage(initialLanguage());
    for (const button of document.querySelectorAll(".language")) {
      button.addEventListener("click", () => {
        try {
          localStorage.setItem(LANGUAGE_KEY, button.dataset.language);
        } catch (error) {
          // the choice then holds for this page load only
        }
        applyLanguage(button.dataset.language);
      });
    }

    // STOP ALL: the button, Space and Esc. Space types a blank only in the device note, and only outside a show.
    $("stop-all").addEventListener("click", () => stopAll("button"));
    const stopKey = (event) => {
      const space = event.key === " " || event.code === "Space";
      if (!space && event.key !== "Escape") return false;
      const typing = event.target instanceof HTMLInputElement && event.target.type === "text";
      return !(space && typing && !inShow());
    };
    window.addEventListener(
      "keydown",
      (event) => {
        if (!stopKey(event)) return;
        event.preventDefault();
        event.stopPropagation();
        if (!event.repeat) stopAll("key");
      },
      true,
    );
    // the release of Space would otherwise press the button that has the focus
    window.addEventListener(
      "keyup",
      (event) => {
        if (stopKey(event)) event.preventDefault();
      },
      true,
    );

    holdButton($("arm"), async () => {
      // the operator went on to a new show: what the note of a silence told belongs to the one before
      if ((await command("arm", "/api/arm", {}, $("show-message"))) !== null) silencedAt = null;
    });
    holdButton($("go"), () => command("go", "/api/go", {}, $("show-message")));
    $("disarm").addEventListener("click", () => command("disarm", "/api/disarm", {}, $("show-message")));
    $("show-problems").addEventListener("scroll", renderMoreProblems, { passive: true });
    $("audio-enable").addEventListener("click", enableAudio);
    $("music-stop").addEventListener("click", () => {
      silenceShow();
      stopMusic("operator");
      render();
    });

    for (const id of ["venue-trim", "venue-bias", "venue-device"]) {
      $(id).addEventListener("input", () => {
        venue.dirty = true;
        venue.message = null;
        render();
      });
    }
    for (const nudge of document.querySelectorAll(".nudge")) {
      nudge.addEventListener("click", () => {
        const field = $("venue-trim");
        const value = Math.max(-1000, Math.min(1000, (Number(field.value) || 0) + Number(nudge.dataset.nudge)));
        field.value = String(value);
        venue.dirty = true;
        venue.message = null;
        render();
      });
    }
    $("venue-save").addEventListener("click", async () => {
      busy.add("venue");
      await saveVenue(false);
      busy.delete("venue");
      render();
    });
    $("venue-save-calibrated").addEventListener("click", async () => {
      busy.add("venue");
      await saveVenue(true);
      busy.delete("venue");
      render();
    });
    $("venue-revert").addEventListener("click", () => {
      venue.dirty = false;
      venue.message = null;
      render();
    });
    $("calibration-toggle").addEventListener("click", () => {
      if (calibration.running) stopCalibration();
      else startCalibration();
      render();
    });

    if (navigator.mediaDevices && navigator.mediaDevices.addEventListener) {
      navigator.mediaDevices.addEventListener("devicechange", onDeviceChange);
    }
    window.addEventListener("beforeunload", (event) => {
      // closing the controlling page ends the heartbeats: the browser asks before it does
      if (state && state.page.controller && ["ARMED", "COUNTDOWN", "RUNNING"].includes(showState())) {
        event.preventDefault();
        event.returnValue = t("unsaved");
      }
    });

    // the heights of the two bars that lie over the page, for the style sheet's scroll padding
    const bars = new ResizeObserver(() => {
      const root = document.documentElement.style;
      root.setProperty("--top-height", `${document.querySelector(".top").offsetHeight}px`);
      root.setProperty("--bottom-height", `${$("show-step").offsetHeight}px`);
    });
    bars.observe(document.querySelector(".top"));
    bars.observe($("show-step"));

    if (!token) {
      streamRefused = true;
      fatal("fatal.token");
      render();
      return;
    }
    consoleClock.step = measureTimerStep();
    openStream();
    measureConsoleClock().then(render, () => {});
    setInterval(() => {
      // a measurement that keeps the show from being armed is not left standing for the whole refresh time
      const poor = Boolean(state && state.audio && state.audio.enabled && !inShow() && clockNeed());
      const due = performance.now() - consoleClock.at >= (poor ? CLOCK_RETRY_MS : CLOCK_REFRESH_MS);
      if (due && !audio.scheduling) measureConsoleClock().then(render, () => {});
    }, CLOCK_RETRY_MS);
    // the countdown, the ages and the "no connection" sign move between two states of the console
    setInterval(() => {
      renderHeader();
      if (state === null) return;
      renderClock();
      if (state.audio && state.audio.enabled) renderAudio();
      if (!connected()) render();
    }, 100);
    audio.logTimer = setInterval(flushAudioLog, 1000);
    setInterval(sendAlive, ALIVE_PERIOD_MS);
  }

  /* For a person at the browser's console and for the page's tests: what the page measured and scheduled. */
  window.RBY1Show = {
    diagnostics() {
      const context = audio.context;
      // the pair of the page's last output read: looking at the page puts no question of its own to the output
      const last = audio.reads.length ? audio.reads[audio.reads.length - 1] : null;
      const stamp = last ? { context_time: last.context, performance_time: last.performance } : null;
      return {
        page: pageId,
        followed_page: followedPage,
        names_followed_page: namesFollowedPage,
        tab_storage: tabStorageWorks,
        language,
        perf_now: performance.now(),
        connected: connected(),
        stream_state: stream ? stream.readyState : null,
        no_room: noRoom,
        alive: { sent: alive.sent, answered: alive.answered, under_way: alive.underWay },
        silenced_at: silencedAt === null ? null : silencedAt.toISOString(),
        console_clock: {
          offset_s: consoleClock.offset,
          rtt_s: consoleClock.rtt,
          step_ms: consoleClock.step,
          uncertainty_s: pageClockUncertainty(),
          age_ms: performance.now() - consoleClock.at,
        },
        audio: {
          load: audio.load,
          enabled: audio.enabled,
          ready: audioReady(),
          re_enable: audio.re_enable,
          current_time: context ? context.currentTime : null,
          output_timestamp: stamp,
          mapping: audio.mapping,
          ...latencies(),
          song: audio.song
            ? {
                show_id: audio.song.showId,
                when: audio.song.when,
                position: audio.song.position,
                joined: audio.song.joined,
                state: audio.song.state,
              }
            : null,
          last_song: audio.lastSong,
          schedule_error: audio.scheduleError,
          log_waiting: audio.log.length,
        },
        calibration: { running: calibration.running, clicks: calibration.count },
      };
    },
    strings() {
      return STRINGS;
    },
    mappingFromReads,
    audioTimeAt,
    measureTimerStep,
    timestampsWithoutLatency,
    latencyNote,
    asksOutput,
    readOutput,
    consoleText,
    storageKeeps,
  };

  start();
})();
