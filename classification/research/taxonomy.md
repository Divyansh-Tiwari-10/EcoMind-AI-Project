# EcoMind image taxonomy

The target has 24 fine-grained product classes. A planned class is not a supported model output. The shipped model remains a 13-output classifier until a category has reviewed training examples, independent evaluation, and an exported model with matching label order.

| ID | Display name | Definition / boundary | Current model status |
|---|---|---|---|
| `mobile_phone` | Mobile phone | Handheld cellular phone, including feature phones if training examples cover them. | Trained as `Smartphone`; do not claim feature-phone coverage without checking data. |
| `tablet` | Tablet / smart tablet | Tablet-sized touchscreen computer, distinct from phone. | Not a separate output; user correction only. |
| `laptop` | Laptop | Portable clamshell computer. | Trained. |
| `desktop_computer` | Desktop computer | Desktop tower or all-in-one computer. | Not trained. |
| `computer_mouse` | Computer mouse | Wired or wireless pointing mouse. | Trained. |
| `keyboard` | Keyboard | Computer keyboard, including common layouts. | Trained. |
| `monitor` | Monitor | Standalone computer display; distinguish televisions only if taxonomy later adds one. | Trained. |
| `speaker` | Speaker | Standalone wired/wireless speaker. | Trained. |
| `earphones` | Earphones | In-ear wired or wireless earphones/earbuds. | Merged with trained `Headphones`; not separable today. |
| `headphones` | Headphones | Over-ear/on-ear headphones. | Merged with trained `Headphones`; not separable today. |
| `charging_cable` | Charging cable | Cable used to connect power/data; distinguish from a power adapter. | Trained as `Cable`. |
| `charger` | Charger / power adapter | Wall or device power adapter. | Trained. |
| `power_bank` | Power bank | Portable rechargeable battery pack in an enclosure with output ports. | Not trained as a separate output; do not equate to generic `Battery`. |
| `smartwatch` | Smartwatch | Wrist-worn connected computing device. | Trained. |
| `digital_camera` | Digital camera | Dedicated digital still/video camera. | Not trained. |
| `battery` | Battery | Cell or battery pack; safety category does not identify chemistry or internal damage. | Trained as a broad `Battery` class; keep safety advice independent of image claims. |
| `pcb` | Printed circuit board (PCB) | Populated or bare printed circuit board. | Trained. |
| `electronic_chip` | Electronic chip | Integrated circuit/package, not a full board. | Not trained. |
| `ram` | RAM / memory module | Removable memory stick/module. | Not trained. |
| `hdd` | Hard disk drive (HDD) | Magnetic hard drive. | Not trained. |
| `ssd` | Solid-state drive (SSD) | Solid-state storage device/module. | Not trained. |
| `cooling_fan` | Computer cooling fan | Electronic/computer cooling fan assembly. | Not trained. |
| `circuit_component` | Circuit component | Discrete electronic component such as resistor, capacitor, diode, or transistor. | Not trained; requires a later decision whether this is one class or several. |
| `electronic_connector` | Electronic connector | Plug, socket, port, or connector component. | Not trained. |

## Label rules

- Store stable machine IDs in `class_names.json`; display labels are presentation text, not model indices.
- Do not merge visibly distinct target classes merely to fill a taxonomy. If separate classes lack data, expose a coarser explicitly named class or say “not yet supported.”
- Define labeling rules and counterexamples before collection. An image with multiple items, an obscured item, or no clear primary object should be marked for review, not assigned by guess.
- Keep product identity/source group metadata separate from class ID so related images cannot cross train/validation/test splits.
- A future unknown state is an inference status, not a 25th electronic product class.
