package ai.omniagi.companion

import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test

class MobileResourceSettingsTest {
    private fun resourceReply() = JSONObject().put("schemaVersion", 1).put("configSha256", "a".repeat(64))
        .put("mode", "manual").put("percent", 50).put("contextTokens", 1024L).put("minimumContextTokens", 512L)

    @Test fun resourceSettingsOnlyExposeAnActualHostCapabilityBoolean() {
        assertNull(MobileResourceSettings.parse(resourceReply()).ramAutoIncrease)
        assertNull(MobileResourceSettings.parse(resourceReply().put("ramAutoIncrease", "true")).ramAutoIncrease)
        assertEquals(false, MobileResourceSettings.parse(resourceReply().put("ramAutoIncrease", false)).ramAutoIncrease)
        assertEquals(true, MobileResourceSettings.parse(resourceReply().put("ramAutoIncrease", true)).ramAutoIncrease)
    }

    @Test fun resourceSettingsSendOnlyAnExactChangedRamPreferenceAfterConfirmation() {
        val stock = setOf("configSha256", "mode", "percent", "contextTokens")
        for (supported in listOf(null, false, true)) {
            val saved = MobileResourceSettings.parse(resourceReply().put("ramAutoIncrease", supported))
            assertEquals(stock, saved.updatePayload("auto", 0, 768L).keys().asSequence().toSet())
            for (selection in listOf(false, true)) {
                val body = saved.updatePayload("manual", 75, 768L, selection)
                if (supported == null || selection == supported) assertEquals(stock, body.keys().asSequence().toSet())
                else {
                    assertEquals(stock + setOf("ramAutoIncrease", "confirmed"), body.keys().asSequence().toSet())
                    assertEquals("a".repeat(64), body.get("configSha256"))
                    assertEquals("manual", body.get("mode"))
                    assertEquals(75, body.get("percent"))
                    assertEquals(768L, body.get("contextTokens"))
                    assertEquals(selection, body.get("ramAutoIncrease"))
                    assertEquals(true, body.get("confirmed"))
                }
            }
        }
    }

    @Test fun resourceSettingsRequireStudioToConfirmTheExactRamPreferenceWritten() {
        assertThrows(IllegalArgumentException::class.java) { MobileResourceSettings.parse(resourceReply(), true) }
        assertThrows(IllegalArgumentException::class.java) { MobileResourceSettings.parse(resourceReply().put("ramAutoIncrease", true), false) }
        assertEquals(false, MobileResourceSettings.parse(resourceReply().put("ramAutoIncrease", false), false).ramAutoIncrease)
    }

    private fun storageReply(mode: String, bytes: Number, automaticIncrease: Any? = null, spillEnabled: Any? = null): JSONObject =
        resourceReply().put("storage", JSONObject().put("mode", mode).put("bytes", bytes)
            .put("automaticIncrease", automaticIncrease).put("spillEnabled", spillEnabled))

    @Test fun storageGbConvertsExactlyToPositiveSafeIntegerBytes() {
        assertEquals(2_125_000_000L, MobileStorageBudget.parseGigabytes("2.125"))
        assertEquals(1_250_000_000L, MobileStorageBudget.parseGigabytes("1,25", ','))
        assertEquals(1L, MobileStorageBudget.parseGigabytes("0.000000001"))
        assertEquals(9_007_199_254_740_991L, MobileStorageBudget.parseGigabytes("9007199.254740991"))
        for (invalid in listOf("0", "-1", "0.0000000001", "9007199.254740992", "1E3", "NaN")) {
            assertNull(MobileStorageBudget.parseGigabytes(invalid))
        }
        assertEquals("2.125", MobileStorageBudget("manual", 2_125_000_000L).gigabytes())
    }

    @Test fun onlyAValidReviewedStorageCapabilityAllowsTheSeparateWrite() {
        for (value in listOf(resourceReply(), storageReply("manual", 0), storageReply("auto", 0.5), storageReply("new-mode", 2))) {
            val saved = MobileResourceSettings.parse(value)
            assertNull(saved.storage)
            assertThrows(IllegalArgumentException::class.java) { saved.confirmedStoragePayload(MobileStorageBudget("manual", 2)) }
        }
        val saved = MobileResourceSettings.parse(storageReply("auto", 0, "true"))
        assertNull(saved.storage?.automaticIncrease)
        assertThrows(IllegalArgumentException::class.java) { saved.confirmedStoragePayload(MobileStorageBudget("manual", 1, true)) }
        assertFalse(saved.confirmedStoragePayload(MobileStorageBudget("manual", 1)).getJSONObject("storage").has("automaticIncrease"))
    }

    @Test fun exactStoragePayloadNeverIncludesRamAndAutoKeepsTheReviewedAmount() {
        val saved = MobileResourceSettings.parse(storageReply("auto", 0, false))
        val manual = saved.confirmedStoragePayload(MobileStorageBudget("manual", 2_125_000_000L, true))
        assertEquals(setOf("configSha256", "confirmed", "storage"), manual.keys().asSequence().toSet())
        assertEquals("a".repeat(64), manual.getString("configSha256"))
        assertEquals(true, manual.get("confirmed"))
        val storage = manual.getJSONObject("storage")
        assertEquals(setOf("mode", "bytes", "automaticIncrease"), storage.keys().asSequence().toSet())
        assertEquals("manual", storage.getString("mode"))
        assertEquals(2_125_000_000L, storage.getLong("bytes"))
        assertEquals(true, storage.get("automaticIncrease"))
        assertEquals(0L, saved.confirmedStoragePayload(MobileStorageBudget("auto", 0, false)).getJSONObject("storage").getLong("bytes"))
        assertThrows(IllegalArgumentException::class.java) { saved.confirmedStoragePayload(MobileStorageBudget("auto", 1, false)) }
        assertThrows(IllegalArgumentException::class.java) { saved.confirmedStoragePayload(MobileStorageBudget("manual", 0, false)) }
    }

    @Test fun receiptConfirmsModeManualBytesAndReviewedBooleanButAllowsAutoRemeasurement() {
        val manual = MobileStorageBudget("manual", 10, false)
        assertEquals(manual, MobileResourceSettings.parse(storageReply("manual", 10, false), expectedStorage = manual).storage)
        for (mismatch in listOf(resourceReply(), storageReply("auto", 10, false), storageReply("manual", 11, false),
            storageReply("manual", 10, true), storageReply("manual", 10))) {
            assertThrows(IllegalArgumentException::class.java) { MobileResourceSettings.parse(mismatch, expectedStorage = manual) }
        }
        assertEquals(12L, MobileResourceSettings.parse(storageReply("auto", 12, true),
            expectedStorage = MobileStorageBudget("auto", 0, true)).storage?.bytes)
    }

    @Test fun spillRequiresAnAdvertisedBooleanAndDoesNotChangeLegacyPayloads() {
        for (field in listOf(null, "true")) {
            val saved = MobileResourceSettings.parse(storageReply("manual", 10, false, field))
            assertNull(saved.storage?.spillEnabled)
            val body = saved.confirmedStoragePayload(MobileStorageBudget("manual", 10, false))
            assertFalse(body.getJSONObject("storage").has("spillEnabled"))
            assertThrows(IllegalArgumentException::class.java) {
                saved.confirmedStoragePayload(MobileStorageBudget("manual", 10, false, true))
            }
        }
        assertEquals(false, MobileResourceSettings.parse(storageReply("manual", 10, false, false)).storage?.spillEnabled)
    }

    @Test fun spillOffSendsNoDriveAccessAndClearsOnlyASupportedAutomaticIncrease() {
        for (supported in listOf(null, true)) {
            val reviewed = MobileResourceSettings.parse(storageReply("manual", 10, supported, true))
            val draft = MobileStorageBudget("manual", 10, supported?.let { false }, false)
            val body = reviewed.confirmedStoragePayload(draft)
            val budget = body.getJSONObject("storage")
            assertEquals(setOf("mode", "bytes", "spillEnabled") + if (supported == null) emptySet() else setOf("automaticIncrease"),
                budget.keys().asSequence().toSet())
            assertEquals(false, budget.get("spillEnabled"))
            if (supported != null) assertEquals(false, budget.get("automaticIncrease"))
            assertThrows(IllegalArgumentException::class.java) { reviewed.confirmedStoragePayload(draft.copy(automaticIncrease = true)) }
            if (supported != null) {
                assertThrows(IllegalArgumentException::class.java) { reviewed.confirmedStoragePayload(draft.copy(automaticIncrease = null)) }
            }
        }
    }

    @Test fun receiptRejectsAMissingOrDifferentSpillStateEvenWhenAutoIsRemeasured() {
        val off = MobileStorageBudget("auto", 0, false, false)
        assertEquals(12L, MobileResourceSettings.parse(storageReply("auto", 12, false, false), expectedStorage = off).storage?.bytes)
        for (mismatch in listOf(null, true, "false")) {
            assertThrows(IllegalArgumentException::class.java) {
                MobileResourceSettings.parse(storageReply("auto", 12, false, mismatch), expectedStorage = off)
            }
        }
    }

    @Test fun spillDriveRequestRequiresAnExplicitTrueHostCapability() {
        for (capability in listOf(null, false, "true", 1)) {
            val saved = MobileResourceSettings.parse(storageReply("manual", 10, false, true).put("canRequestSpillDrives", capability))
            assertFalse(saved.canRequestSpillDrives)
            assertThrows(IllegalArgumentException::class.java) { saved.confirmedSpillDriveRequest() }
        }
    }

    @Test fun confirmedSpillDriveRequestCarriesOnlyTheReviewedHashAndIntent() {
        val saved = MobileResourceSettings.parse(storageReply("manual", 10, false, true).put("canRequestSpillDrives", true))
        assertTrue(saved.canRequestSpillDrives)
        val request = saved.confirmedSpillDriveRequest()
        assertEquals(setOf("configSha256", "confirmed", "requestSpillDrives"), request.keys().asSequence().toSet())
        assertEquals("a".repeat(64), request.getString("configSha256"))
        assertEquals(true, request.get("confirmed"))
        assertEquals(true, request.get("requestSpillDrives"))
    }
}
