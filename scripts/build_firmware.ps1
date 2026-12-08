param(
    [string]$Python = "",
    [string]$Output = ""
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$firmwareDir = Join-Path $repoRoot "firmware\stm32f103"
$buildDir = Join-Path $firmwareDir "build"
$objectDir = Join-Path $buildDir "obj"

if (-not $Python) {
    $Python = Join-Path $repoRoot ".venv\Scripts\python.exe"
}
if (-not (Test-Path -LiteralPath $Python)) {
    throw "Python interpreter not found: $Python"
}
if (-not $Output) {
    $Output = Join-Path $repoRoot "reports\p7_acceptance.json"
}

New-Item -ItemType Directory -Force -Path $buildDir, $objectDir | Out-Null

& $Python -m ziglang version
if ($LASTEXITCODE -ne 0) { throw "Zig version check failed" }

Push-Location $firmwareDir
try {
    & $Python -m ziglang cc -std=c11 -O2 -Wall -Wextra -Werror `
        -Iinclude -Igenerated `
        src/ferc_engine.c src/ferc_policy.c `
        generated/model_data.c generated/policy_data.c generated/golden_data.c `
        tests/host_test.c -o build/host_test.exe
    if ($LASTEXITCODE -ne 0) { throw "Host firmware build failed" }
    & build/host_test.exe
    if ($LASTEXITCODE -ne 0) { throw "Host golden vectors failed" }

    $common = @(
        "-target", "thumb-freestanding-eabi",
        "-mcpu=cortex_m3", "-mfloat-abi=soft",
        "-ffreestanding", "-fno-builtin", "-Os",
        "-fno-exceptions", "-fno-unwind-tables",
        "-fno-asynchronous-unwind-tables",
        "-Wall", "-Wextra", "-Werror",
        "-ffunction-sections", "-fdata-sections",
        "-Iinclude", "-Igenerated"
    )
    $sources = @{
        "startup.o" = "src/startup.c"
        "mcu_main.o" = "src/mcu_main.c"
        "ferc_engine.o" = "src/ferc_engine.c"
        "ferc_policy.o" = "src/ferc_policy.c"
        "uart.o" = "src/uart.c"
        "model_data.o" = "generated/model_data.c"
        "policy_data.o" = "generated/policy_data.c"
    }
    foreach ($entry in $sources.GetEnumerator()) {
        $object = Join-Path "build\obj" $entry.Key
        & $Python -m ziglang cc @common -c $entry.Value -o $object
        if ($LASTEXITCODE -ne 0) { throw "Cross compile failed: $($entry.Value)" }
    }

    & $Python -m ziglang ld.lld --Map=build/firmware.map -T linker.ld `
        --gc-sections -o build/firmware.elf `
        build/obj/startup.o build/obj/mcu_main.o `
        build/obj/ferc_engine.o build/obj/ferc_policy.o `
        build/obj/uart.o build/obj/model_data.o build/obj/policy_data.o
    if ($LASTEXITCODE -ne 0) { throw "Cortex-M3 link failed" }

    & $Python -m ziglang objcopy -O binary `
        build/firmware.elf build/firmware.bin
    if ($LASTEXITCODE -ne 0) { throw "Firmware binary conversion failed" }

    $generatedManifest = Get-Content -Raw generated\manifest.json | ConvertFrom-Json
    if ($generatedManifest.stage -eq "Q15_COMPLETE_POLICY_EXPORT") {
        $prebuiltDir = Join-Path $firmwareDir "prebuilt"
        $prebuiltName = "ferc-complete-motionsense-s42.bin"
        $prebuiltPath = Join-Path $prebuiltDir $prebuiltName
        Copy-Item -LiteralPath build\firmware.bin -Destination $prebuiltPath -Force
        $prebuiltHash = (Get-FileHash -LiteralPath $prebuiltPath -Algorithm SHA256).Hash.ToLowerInvariant()
        [ordered]@{
            file = $prebuiltName
            target = "STM32F103C8T6"
            load_address = "0x08000000"
            size_bytes = (Get-Item -LiteralPath $prebuiltPath).Length
            sha256 = $prebuiltHash
            source_run = $generatedManifest.source_run
            model_scope = $generatedManifest.scope
            toolchain = "Zig 0.16.0"
            build_flags = "-target thumb-freestanding-eabi -mcpu=cortex_m3 -mfloat-abi=soft -Os"
            hardware_status = "NOT_PROGRAMMED"
        } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $prebuiltDir "manifest.json") -Encoding utf8
    }
}
finally {
    Pop-Location
}

& $Python (Join-Path $repoRoot "scripts\verify_p7.py") `
    --firmware-elf (Join-Path $buildDir "firmware.elf") `
    --firmware-bin (Join-Path $buildDir "firmware.bin") `
    --host-test (Join-Path $buildDir "host_test.exe") `
    --run-host --output $Output
if ($LASTEXITCODE -ne 0) { throw "P7 verification failed" }
