# Wiring illustration prompt archive

Generated with the built-in image_gen tool; no API fallback. This is an educational assembly illustration, not a measured circuit result. Source photograph was context, not an edit target; pin positions are deliberately schematic.

## Initial generation

Create one clear, technically exact Chinese beginner wiring diagram, landscape, high-resolution about 2400x1600, white background, flat engineering educational style, generous spacing and large legible Simplified Chinese. This is a practical wiring instruction, not a photograph and not a research result. Title: “STM32 第一阶段接线：公开数据回放 + 调试”. Subtitle: “按板上针脚名称接线；模块框内针脚仅示意，不代表实物排列”. Main large panel should show a computer at top, CMSIS-DAP debugger at left, STM32F103C8T6 board as center rectangle, INA226 module at right, a small breadboard power rail below. Exactly follow these named connections, label every endpoint clearly and do not add any unlisted electrical connection.
PC USB cable 1 goes ONLY to STM32 board port labelled “USB TO UART｜供电 + 数据”. PC USB cable 2 goes ONLY to CMSIS-DAP USB. STM32 second port labelled “USB DEVICE｜本阶段不接” shown disconnected.
Four debugger wires, each with its own distinct trace:
DAP “DIO” green wire to STM32 “TMS / PA13”.
DAP “CLK” purple wire to STM32 “TCK / PA14”.
DAP “GND” black wire to STM32 “GND”.
DAP “RST” orange DASHED optional wire to STM32 “RST”, label “可选”.
DAP “3V3” shown as an unconnected insulated endpoint with text “不接电源线”. No DAP power wire goes anywhere.
STM32 “3V3” red wire to breadboard “红轨：3.3 V”, and from that same red rail to INA226 “VCC”.
STM32 “GND” black wire to breadboard “蓝轨：GND”, and from that same ground rail to INA226 “GND”.
STM32 “B6 / PB6” blue wire to INA226 “SCL”.
STM32 “B7 / PB7” teal wire to INA226 “SDA”.
INA226 “IN+”, “IN−”, “VBS”, “ALERT” are four clearly unconnected pins within separate part of the INA226 module. Text next to them “本图暂不接：尚未组成电流测量回路”. This is essential. Do not connect these to ground, USB, battery, any other wire.
No ICM20948, battery or charger wired in main panel. Small grey callout: “ICM-20948、电池、TP4056：核对模块后再接”.
Main-panel note: “INA226 四线是供电与通信预接线；现有固件尚未读取 INA226，接好不等于已能测功耗”.
Bottom strip with three compact illustrated rules:
1 “先断电接线，再用万用表确认无短路”.
2 “面包板：同编号 a–e 一组、f–j 一组，中槽两侧不通；长电源轨先测通断”. Show TWO separate five-hole groups and a visible nonconductive gap, do not accidentally bridge the groups.
3 “红蓝线只是标记；本图红轨只接 3.3 V，禁止接 5 V 或电池原始输出”.
Use labeled terminals rather than realistic guessed physical header locations. Keep signal traces separate and readable with no ambiguous crossings; junctions have solid round dots; crossing wires do not imply connections. Color coding red only 3.3V, black grounds, blue and teal I2C, green and purple SWD, orange dashed reset. Clean professional accurate schematic, no decorative electrical components, no fictitious measurements, no claim of validated assembled system. All Chinese labels must be accurate.

## Required correction

The initial render incorrectly branched USB cable 1 to USB DEVICE. It is not the assembly reference. The final edited render must pass visual review before use.

Edit this wiring diagram with ONE essential correction. The black USB cable 1 currently branches to BOTH STM32 USB TO UART and USB DEVICE, which contradicts the required circuit. Remove the entire branch to USB DEVICE; USB DEVICE must have NO cable and NO grey plug on it. Draw exactly ONE unbranched black USB cable from the PC to ONLY the STM32 USB TO UART connector (the left connector at top of STM32). The PC must have exactly two cable routes: USB cable 2 to debugger, USB cable 1 to USB TO UART. The label USB DEVICE 本阶段不接 remains visible, and an open/disconnected port icon is okay, but absolutely no wire may end there. Adjust the small USB线1 arrow to point to its correct single cable. Keep all other content, all Chinese text, layout, SWD wires, I2C wires, breadboard rails and diagram connections unchanged. This correction is mandatory for electrical accuracy. Do not introduce any other connections.

## Final cable continuity correction

The first correction removed the unwanted branch but left the PC endpoint visually floating. The next edit must join it to the PC while keeping USB DEVICE disconnected.

undefined
