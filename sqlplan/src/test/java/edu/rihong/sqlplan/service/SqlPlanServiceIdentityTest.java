package edu.rihong.sqlplan.service;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;

class SqlPlanServiceIdentityTest {
    @TempDir
    Path temporaryDirectory;

    @Test
    void hashesTheSuppliedRuntimeJarContents() throws Exception {
        Path runtimeJar = temporaryDirectory.resolve("sqlplan-runtime.jar");
        Files.writeString(runtimeJar, "abc");

        Map<String, Object> metadata = new SqlPlanServiceIdentity(runtimeJar)
                .requireMetadata();

        assertEquals(1, metadata.get("metadata_version"));
        assertEquals("sqlplan", metadata.get("service"));
        assertEquals(SqlPlanServiceIdentity.RUNTIME_CLASS, metadata.get("runtime_class"));
        @SuppressWarnings("unchecked")
        Map<String, Object> artifact = (Map<String, Object>) metadata.get("artifact");
        assertEquals("jar", artifact.get("kind"));
        assertEquals(
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
                artifact.get("sha256")
        );
        assertFalse(metadata.toString().contains(runtimeJar.toString()));
    }

    @Test
    void refusesToIdentifyAClassesDirectoryAsTheRuntimeArtifact() {
        SqlPlanServiceIdentity identity = new SqlPlanServiceIdentity(temporaryDirectory);

        assertThrows(
                ServiceIdentityUnavailableException.class,
                identity::requireMetadata
        );
    }
}
