# Time, location and everyday utilities

Ask Omni for the current time, a reminder, a calculation, a unit conversion or a map. These actions use the selected brain's permissions in **Tools & permissions**.

| What you need | Example request |
| --- | --- |
| Date and time | “What time is it here and in Tokyo?” |
| Reminder | “Remind me in ten minutes.” |
| Scheduled work | “In an hour, continue reviewing this report.” |
| Stopwatch | “Start a stopwatch for this task and record a lap when the download finishes.” |
| Location | “Check my current location.” |
| Map | “Show these coordinates on a map.” |
| Calculator | “Calculate the square root of 81 plus the sine of pi over two.” |
| Conversion | “Convert ten miles to kilometres.” |

## Date, time and reminders

**Date & time** reads the host clock, including UTC, local time and the time zone. For a brain running on a server, this is the server's clock. You can request another IANA time zone, such as `America/Chicago` or `Asia/Tokyo`.

**Reminders & timers** supports a delay, a specific date and time, repeated intervals, and named tracker events. A schedule can show a notification, wake the brain to work on a saved task, or run an explicitly enabled action file.

Omni must remain running to deliver schedules. A scheduled brain wakeup does not turn on or wake the computer. Loading an unloaded brain when the task is due needs the schedule's explicit `loadWhenDue` option and available resources. Busy, unloaded, permission-blocked or uncertain work stays visible for review.

Ask the brain to list, edit, pause, resume or cancel a saved schedule. Cancelling stops future occurrences; it does not undo work already completed. Repeated schedules can combine missed intervals into one occurrence or skip them, rather than executing a backlog automatically.

Use [calendars](calendars.md) for events stored in Google, Outlook or iCloud. Omni's reminders are local saved schedules.

## Stopwatches

**Stopwatch & laps** measures elapsed time with a monotonic clock, so changing the system date does not change the duration. You can start, inspect, pause, resume or reset a stopwatch and record laps.

After a restart, stopwatches pause. Any interval that was not measured is identified rather than guessed. The tool can also read recorded output speed from previous turns; that history describes observed performance, not an exact prediction of the next task.

## Location and maps

**Location / GPS** requests one location reading through the host's device-location provider. Both Omni permission and the operating system's location access must allow it. The result includes coordinates, capture time and reported accuracy. High accuracy can be requested, but the provider may use methods other than GPS. This is a single reading, not continuous tracking.

On a remote host, location belongs to that host; opening its workspace does not forward your laptop or phone location.

The default map displays supplied coordinates offline. For place search or reverse lookup, open **Tools & permissions → Private map connections** and add a Photon service you operate or are authorized to use. Enter its exact search endpoint, attribution, timing/cache settings and credential if needed, then choose **Save reviewed connection**.

For map imagery, open **Optional basemaps → Add basemap**. Available sources are authorized XYZ raster services and Mapbox Static Images with a compatible agreement. Configure the source, attribution and any required credential, review the retention/learning/export terms, and enable it. No public geocoder or tile service is selected automatically.

Read [map connections](maps-presets.md) and [optional basemaps](map-basemaps.md) for detailed setup.

## Calculator

The calculator handles arithmetic locally. It accepts decimal and scientific numbers, parentheses, `+ - * / % ^`, and unary signs.

- Powers associate to the right: `2^3^2` is `512`.
- `-2^2` is `-4`; `(-2)^2` is `4`.
- `%` means signed remainder, not percentage: `-5 % 3` is `-2`.
- Multiplication is explicit: write `2*pi`, not `2pi`.
- Trigonometric angles use radians; `log` is the natural logarithm.

Constants `pi` and `e` and function names are case-insensitive. Functions are `sqrt`, `abs`, `round`, `floor`, `ceil`, `sin`, `cos`, `log`, `exp`, `pow`, `min` and `max`.

The calculator uses ordinary binary floating-point arithmetic. Some decimal results therefore have rounding error, and `round` uses JavaScript's tie rule toward positive infinity rather than financial/banker's rounding. Invalid expressions, division by zero and nonfinite results return an error. Expressions do not execute JavaScript or shell commands.

## Unit conversions

Ask for a conversion, or list the supported units if the name could be ambiguous. Exact tool unit codes are case-sensitive.

| Category | Codes |
| --- | --- |
| Length | `m km cm mm um nm in ft yd mi nmi` |
| Mass | `kg g mg ug t lb oz st` |
| Temperature | `K degC degF` |
| Fixed elapsed time | `ns us ms s min h d wk` |
| Area | `m2 km2 cm2 mm2 ha acre in2 ft2 mi2` |
| Volume | `L mL m3 cm3 USgal USqt USpt USflOz impGal` |
| Speed | `m/s km/h mph kn ft/s` |
| Data | `bit B kbit Mbit Gbit Tbit kB MB GB TB PB KiB MiB GiB TiB PiB` |

`MB` is one million bytes; `MiB` is 1,048,576 bytes. One byte is eight bits. Use `USgal` or `impGal` rather than an ambiguous “gallon.” `t` means metric tonne.

Duration conversion treats a day as 24 hours and a week as seven days. Calendar months and years need date-aware handling and are not fixed units. Currency conversion needs a source for current exchange rates and is not included in the offline converter.

## Time-zone and duration conversion

Time-zone conversion takes an exact instant and a named zone. Include `Z` or a UTC offset in the input, for example `2030-01-02T15:00:00Z`. Use `America/Chicago`, `Asia/Kathmandu`, `UTC` or `GMT`, rather than ambiguous abbreviations such as `CST`. The output preserves the instant and applies the runtime's installed daylight-saving rules.

A duration conversion turns a whole number of milliseconds into signed days, hours, minutes, seconds and milliseconds. For example, `90061001` becomes `P1DT1H1M1.001S`.

## Tool reference

| Tool | Actions |
| --- | --- |
| `system.time` | `now`, with optional `timeZone` |
| `studio.schedule` | `create`, `status`, `list`, `edit`, `pause`, `resume`, `cancel`, `occurrences`, `occurrence`, `resume-occurrence`, `signal` |
| `studio.stopwatch` | `start`, `status`, `list`, `laps`, `lap`, `pause`, `resume`, `reset`, `performance` |
| `system.location` | `capabilities`, `current` |
| `maps.search` | `connections`, `search`, `reverse` |
| `maps.display` | `show`, `basemaps`, `basemap` |
| `utility.calculate` | `evaluate` |
| `utility.convert` | `list`, `units`, `time`, `duration` |
| `user.info` | `get` reads the profile details the user saved |
| `system.stats` | `snapshot` reads available host resource and sensor information |

Example arguments:

```json
{
  "label": "Ten-minute reminder",
  "kind": "timer",
  "delayMs": 600000,
  "delivery": "notify"
}
```

```json
{ "expression": "sqrt(81) + sin(pi / 2)" }
```

```json
{ "value": 10, "from": "mi", "to": "km" }
```

```json
{ "instant": "2030-01-02T15:00:00Z", "timeZone": "Asia/Kathmandu" }
```

A location request may set `enableHighAccuracy`, `timeoutMs` and `maximumAgeMs`. The defaults request a fresh reading with a 15-second timeout. The maximum timeout is 60 seconds.

Calculator expressions are limited to 4,096 characters, 512 tokens, 64 nesting levels and 256 operations, with at most 32 arguments to `min` or `max`. These are tool input limits.
