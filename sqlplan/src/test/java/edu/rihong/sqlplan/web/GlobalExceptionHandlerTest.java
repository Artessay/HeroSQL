package edu.rihong.sqlplan.web;

import edu.rihong.sqlplan.service.LogicalPlanGenerationException;
import edu.rihong.sqlplan.service.ServiceIdentityUnavailableException;
import org.junit.jupiter.api.Test;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;

class GlobalExceptionHandlerTest {
    private final GlobalExceptionHandler handler = new GlobalExceptionHandler();

    @Test
    void querySpecificPlanFailureReturnsUnprocessableEntity() {
        LogicalPlanGenerationException failure = new LogicalPlanGenerationException(
                "Unable to generate a logical plan for the supplied SQL",
                new Exception("invalid SQL")
        );

        ResponseEntity<?> response = handler.handleLogicalPlanGenerationException(failure);

        assertEquals(HttpStatus.UNPROCESSABLE_ENTITY, response.getStatusCode());
        ProblemDetail body = assertInstanceOf(ProblemDetail.class, response.getBody());
        assertEquals("LOGICAL_PLAN_GENERATION_ERROR", body.getType());
        assertEquals(422, body.getStatus());
    }

    @Test
    void unexpectedServiceFailureRemainsInternalServerError() {
        ResponseEntity<?> response = handler.handleAllExceptions(
                new Exception("dependency failed")
        );

        assertEquals(HttpStatus.INTERNAL_SERVER_ERROR, response.getStatusCode());
        ProblemDetail body = assertInstanceOf(ProblemDetail.class, response.getBody());
        assertEquals("ERROR", body.getType());
        assertEquals(500, body.getStatus());
    }

    @Test
    void unavailableRuntimeIdentityReturnsServiceUnavailable() {
        ResponseEntity<?> response = handler.handleServiceIdentityUnavailable(
                new ServiceIdentityUnavailableException()
        );

        assertEquals(HttpStatus.SERVICE_UNAVAILABLE, response.getStatusCode());
        ProblemDetail body = assertInstanceOf(ProblemDetail.class, response.getBody());
        assertEquals("SERVICE_IDENTITY_UNAVAILABLE", body.getType());
        assertEquals(503, body.getStatus());
    }
}
