package ai.omniagi.companion

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test

class MobileRegionalProjectionSettingsTest {
    private val hash = "b".repeat(64)
    private val first = "cuda:GPU-12345678-1234-1234-1234-123456789abc"
    private val second = "cuda:GPU-87654321-4321-4321-4321-cba987654321"
    private val route = MobileRegionalProjectionRoute("mini-region-1", second)

    private fun reply(regional: JSONObject? = null): JSONObject = JSONObject("""
        {"schemaVersion":1,"configSha256":"$hash","allowAutomaticIncrease":false,"devices":[
          {"id":"$first","label":"Observed CUDA","kind":"gpu","backend":"cuda","totalBytes":8192,
            "availableBytes":4096,"unifiedMemory":false,"allocation":{"deviceId":"$first","enabled":true,
              "mode":"manual","percent":90,"autoIncrease":false}}]}
    """.trimIndent()).put("regionalProjection", regional)

    private fun projection(enabled: Boolean = true, vararg routes: Pair<String, String>): JSONObject = JSONObject()
        .put("regionIds", JSONArray(listOf("mini-region-0", "mini-region-1")))
        .put("deviceIds", JSONArray(listOf(first, second)))
        .put("enabled", enabled)
        .put("routes", JSONArray(routes.map { (regionId, deviceId) ->
            JSONObject().put("regionId", regionId).put("deviceId", deviceId)
        }))

    private fun cohort(configured: List<String>, enabled: Boolean = false, vararg routes: Pair<String, String>): JSONObject =
        projection(enabled, *routes).put("deviceIds", JSONArray(configured))
            .put("candidateDeviceIds", JSONArray(listOf(first, second)))

    @Test fun olderHostOmitsRegionalSupportButStillAllowsAllocation() {
        val saved = OmniGatewayClient.validatedAcceleratorSettings(reply())
        assertNull(saved.regionalProjection)
        assertEquals(first, OmniGatewayClient.confirmedAcceleratorUpdate(saved, saved.devices.single().allocation)
            .getJSONObject("allocation").getString("deviceId"))
        assertThrows(IllegalArgumentException::class.java) {
            OmniGatewayClient.confirmedRegionalProjectionUpdate(saved, MobileRegionalProjectionUpdate(true, listOf(route)))
        }
    }

    @Test fun exactRegionalWriteContainsOnlySelectedRoutesAndSupportsUnobservedConfiguredIds() {
        val saved = OmniGatewayClient.validatedAcceleratorSettings(reply(projection(false)))
        assertEquals(listOf(first, second), saved.regionalProjection?.deviceIds)
        assertEquals(listOf(first), saved.devices.map { it.id })
        val body = OmniGatewayClient.confirmedRegionalProjectionUpdate(saved, MobileRegionalProjectionUpdate(true, listOf(route)))
        assertEquals(setOf("configSha256", "confirmed", "regionalProjection"), body.keys().asSequence().toSet())
        assertEquals(hash, body.getString("configSha256"))
        assertEquals(true, body.get("confirmed"))
        val regional = body.getJSONObject("regionalProjection")
        assertEquals(setOf("enabled", "routes"), regional.keys().asSequence().toSet())
        assertEquals(true, regional.get("enabled"))
        val routes = regional.getJSONArray("routes")
        assertEquals(1, routes.length())
        assertEquals(setOf("regionId", "deviceId"), routes.getJSONObject(0).keys().asSequence().toSet())
        assertEquals("mini-region-1", routes.getJSONObject(0).getString("regionId"))
        assertEquals(second, routes.getJSONObject(0).getString("deviceId"))
    }

    @Test fun disablingWritesNoRoutesAndRejectsUnreviewedOrDuplicateAssignments() {
        val saved = OmniGatewayClient.validatedAcceleratorSettings(reply(projection(true, "mini-region-1" to second)))
        val disabled = OmniGatewayClient.confirmedRegionalProjectionUpdate(saved, MobileRegionalProjectionUpdate(false, emptyList()))
            .getJSONObject("regionalProjection")
        assertEquals(false, disabled.get("enabled"))
        assertEquals(0, disabled.getJSONArray("routes").length())
        for (invalid in listOf(
            MobileRegionalProjectionUpdate(false, listOf(route)),
            MobileRegionalProjectionUpdate(true, listOf(route.copy(regionId = "mini-region-2"))),
            MobileRegionalProjectionUpdate(true, listOf(route.copy(deviceId = "ram:system"))),
            MobileRegionalProjectionUpdate(true, listOf(route, route.copy(deviceId = first))),
        )) assertThrows(IllegalArgumentException::class.java) { OmniGatewayClient.confirmedRegionalProjectionUpdate(saved, invalid) }
    }

    @Test fun receiptMustMatchReviewedEnableAndEveryMappingButAllowsDifferentOrder() {
        val draft = MobileRegionalProjectionUpdate(true,
            listOf(MobileRegionalProjectionRoute("mini-region-0", first), route))
        val saved = OmniGatewayClient.validatedAcceleratorSettings(
            reply(projection(true, "mini-region-1" to second, "mini-region-0" to first)), draft)
        assertEquals(true, saved.regionalProjection?.enabled)
        assertEquals(setOf(draft.routes[0], route), saved.regionalProjection?.routes?.toSet())
        for (mismatch in listOf(reply(), reply(projection(false)), reply(projection(true, "mini-region-1" to second)),
            reply(projection(true, "mini-region-1" to first, "mini-region-0" to second)))) {
            assertThrows(IllegalArgumentException::class.java) { OmniGatewayClient.validatedAcceleratorSettings(mismatch, draft) }
        }
    }

    @Test fun advertisedRoutesCannotReferToUnknownTargetsOrRepeatRegions() {
        for (invalid in listOf(projection(true, "mini-region-2" to first),
            projection(true, "mini-region-1" to "ram:system"),
            projection(true, "mini-region-1" to first, "mini-region-1" to second))) {
            assertThrows(IllegalArgumentException::class.java) { OmniGatewayClient.validatedAcceleratorSettings(reply(invalid)) }
        }
    }

    @Test fun candidateReviewCannotOmitADeviceThatIsAlreadyConfigured() {
        val incomplete = projection(false).put("candidateDeviceIds", JSONArray(listOf(first)))
        assertThrows(IllegalArgumentException::class.java) { OmniGatewayClient.validatedAcceleratorSettings(reply(incomplete)) }
    }

    @Test fun initialCohortWritesOnlyTheExplicitFixedSetAndAssignments() {
        val saved = OmniGatewayClient.validatedAcceleratorSettings(reply(cohort(emptyList())))
        assertEquals(emptyList<String>(), saved.regionalProjection?.deviceIds)
        assertEquals(listOf(first, second), saved.regionalProjection?.candidateDeviceIds)
        val draft = MobileRegionalProjectionUpdate(true,
            listOf(MobileRegionalProjectionRoute("mini-region-0", first), route), listOf(first, second))
        val body = OmniGatewayClient.confirmedRegionalProjectionUpdate(saved, draft)
        assertEquals(setOf("configSha256", "confirmed", "regionalProjection"), body.keys().asSequence().toSet())
        val regional = body.getJSONObject("regionalProjection")
        assertEquals(setOf("enabled", "routes", "deviceIds"), regional.keys().asSequence().toSet())
        assertEquals(true, regional.get("enabled"))
        val devices = regional.getJSONArray("deviceIds")
        assertEquals(2, devices.length())
        assertEquals(first, devices.getString(0))
        assertEquals(second, devices.getString(1))
        assertEquals(2, regional.getJSONArray("routes").length())
    }

    @Test fun explicitDeviceSetupRejectsUnreviewedOrUnassignedDevicesAndLegacyRequests() {
        val saved = OmniGatewayClient.validatedAcceleratorSettings(reply(cohort(listOf(first, second))))
        for (invalid in listOf(
            MobileRegionalProjectionUpdate(false, emptyList(), listOf("mps:0")),
            MobileRegionalProjectionUpdate(false, emptyList(), listOf(first, first)),
            MobileRegionalProjectionUpdate(false, emptyList(), listOf(first, second)),
            MobileRegionalProjectionUpdate(false, listOf(route), listOf(second)),
            MobileRegionalProjectionUpdate(true, emptyList(), emptyList()),
            MobileRegionalProjectionUpdate(true, listOf(route), listOf(first, second)),
            MobileRegionalProjectionUpdate(true, listOf(route), listOf(first)),
        )) assertThrows(IllegalArgumentException::class.java) { OmniGatewayClient.confirmedRegionalProjectionUpdate(saved, invalid) }
        val legacy = OmniGatewayClient.validatedAcceleratorSettings(reply(projection(false)))
        assertThrows(IllegalArgumentException::class.java) {
            OmniGatewayClient.confirmedRegionalProjectionUpdate(legacy, MobileRegionalProjectionUpdate(false, emptyList(), emptyList()))
        }
    }

    @Test fun removingDevicesChecksTheExactSavedSetEvenWithoutRoutes() {
        val saved = OmniGatewayClient.validatedAcceleratorSettings(reply(cohort(listOf(first, second), true,
            "mini-region-0" to first, "mini-region-1" to second)))
        for (ids in listOf(emptyList(), listOf(second))) {
            val draft = MobileRegionalProjectionUpdate(false, emptyList(), ids)
            val regional = OmniGatewayClient.confirmedRegionalProjectionUpdate(saved, draft).getJSONObject("regionalProjection")
            assertEquals(ids.size, regional.getJSONArray("deviceIds").length())
            assertEquals(0, regional.getJSONArray("routes").length())
            assertEquals(ids, OmniGatewayClient.validatedAcceleratorSettings(reply(cohort(ids)), draft).regionalProjection?.deviceIds)
            assertThrows(IllegalArgumentException::class.java) {
                OmniGatewayClient.validatedAcceleratorSettings(reply(cohort(listOf(first))), draft)
            }
        }
    }
}
