package edu.rihong.sqlplan.service;

import edu.rihong.sqlplan.SqlPlanApplication;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Component;

import java.io.IOException;
import java.io.InputStream;
import java.net.URI;
import java.net.URISyntaxException;
import java.net.URL;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.CodeSource;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import java.util.Locale;
import java.util.Map;

/** Immutable identity of the executable artifact serving logical plans. */
@Component
public final class SqlPlanServiceIdentity {
    static final String RUNTIME_CLASS = "edu.rihong.sqlplan.SqlPlanApplication";

    private static final Logger logger = LoggerFactory.getLogger(SqlPlanServiceIdentity.class);

    private final Map<String, Object> metadata;

    public SqlPlanServiceIdentity() {
        this(loadRuntimeIdentity());
    }

    SqlPlanServiceIdentity(Path runtimeArtifact) {
        this(loadIdentity(runtimeArtifact));
    }

    private SqlPlanServiceIdentity(IdentityState state) {
        this.metadata = state.metadata();
        if (metadata == null) {
            logger.warn(
                    "sqlplan runtime artifact identity is unavailable ({})",
                    state.failureType()
            );
        }
    }

    public Map<String, Object> requireMetadata() {
        if (metadata == null) {
            throw new ServiceIdentityUnavailableException();
        }
        return metadata;
    }

    private static IdentityState loadRuntimeIdentity() {
        try {
            return loadIdentity(resolveRuntimeArtifact());
        } catch (RuntimeException | URISyntaxException exception) {
            return IdentityState.unavailable(exception);
        }
    }

    private static IdentityState loadIdentity(Path runtimeArtifact) {
        try {
            Path resolvedArtifact = runtimeArtifact.toRealPath();
            String fileName = resolvedArtifact.getFileName().toString().toLowerCase(Locale.ROOT);
            if (!Files.isRegularFile(resolvedArtifact) || !fileName.endsWith(".jar")) {
                throw new IllegalArgumentException("runtime code source is not a regular JAR");
            }
            Map<String, Object> artifact = Map.of(
                    "kind", "jar",
                    "sha256", sha256(resolvedArtifact)
            );
            return IdentityState.available(Map.of(
                    "metadata_version", 1,
                    "service", "sqlplan",
                    "runtime_class", RUNTIME_CLASS,
                    "artifact", artifact
            ));
        } catch (IOException | RuntimeException exception) {
            return IdentityState.unavailable(exception);
        }
    }

    private static Path resolveRuntimeArtifact() throws URISyntaxException {
        CodeSource codeSource = SqlPlanApplication.class
                .getProtectionDomain()
                .getCodeSource();
        if (codeSource == null || codeSource.getLocation() == null) {
            throw new IllegalStateException("runtime code source is missing");
        }

        URL location = codeSource.getLocation();
        if ("file".equalsIgnoreCase(location.getProtocol())) {
            return Path.of(location.toURI());
        }

        String external = location.toExternalForm();
        if (external.startsWith("jar:")) {
            external = external.substring("jar:".length());
        }
        if (external.startsWith("nested:")) {
            String nestedPath = external.substring("nested:".length());
            int separator = nestedPath.indexOf("/!");
            if (separator < 0) {
                throw new IllegalStateException("unsupported nested runtime code source");
            }
            return Path.of(URI.create("file:" + nestedPath.substring(0, separator)));
        }
        if (external.startsWith("file:")) {
            int separator = external.indexOf("!/");
            String artifactUri = separator < 0 ? external : external.substring(0, separator);
            return Path.of(URI.create(artifactUri));
        }
        throw new IllegalStateException("unsupported runtime code source protocol");
    }

    private static String sha256(Path path) throws IOException {
        final MessageDigest digest;
        try {
            digest = MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException exception) {
            throw new IllegalStateException("SHA-256 is unavailable", exception);
        }
        try (InputStream stream = Files.newInputStream(path)) {
            byte[] buffer = new byte[1024 * 1024];
            int bytesRead;
            while ((bytesRead = stream.read(buffer)) != -1) {
                digest.update(buffer, 0, bytesRead);
            }
        }
        return HexFormat.of().formatHex(digest.digest());
    }

    private record IdentityState(Map<String, Object> metadata, String failureType) {
        private static IdentityState available(Map<String, Object> metadata) {
            return new IdentityState(metadata, null);
        }

        private static IdentityState unavailable(Exception exception) {
            return new IdentityState(null, exception.getClass().getSimpleName());
        }
    }
}
