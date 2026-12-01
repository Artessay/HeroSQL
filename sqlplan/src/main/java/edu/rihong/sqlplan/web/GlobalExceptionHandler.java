package edu.rihong.sqlplan.web;

import edu.rihong.sqlplan.service.LogicalPlanGenerationException;
import edu.rihong.sqlplan.service.ServiceIdentityUnavailableException;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.web.bind.annotation.ControllerAdvice;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.http.ResponseEntity;
import org.springframework.http.HttpStatus;

@ControllerAdvice
public class GlobalExceptionHandler {
    private static final Logger logger = LoggerFactory.getLogger(GlobalExceptionHandler.class);

    @ExceptionHandler(LogicalPlanGenerationException.class)
    public ResponseEntity<?> handleLogicalPlanGenerationException(
            LogicalPlanGenerationException ex
    ) {
        logger.info("Logical plan generation failed: {}", ex.getMessage());

        ProblemDetail error = new ProblemDetail();
        error.setType("LOGICAL_PLAN_GENERATION_ERROR");
        error.setTitle("Logical Plan Generation Failed");
        error.setStatus(HttpStatus.UNPROCESSABLE_ENTITY.value());
        error.setDetail(ex.getMessage());
        return ResponseEntity
                .status(HttpStatus.UNPROCESSABLE_ENTITY)
                .body(error);
    }

    @ExceptionHandler(ServiceIdentityUnavailableException.class)
    public ResponseEntity<?> handleServiceIdentityUnavailable(
            ServiceIdentityUnavailableException ex
    ) {
        logger.warn("sqlplan service identity is unavailable");

        ProblemDetail error = new ProblemDetail();
        error.setType("SERVICE_IDENTITY_UNAVAILABLE");
        error.setTitle("Service Identity Unavailable");
        error.setStatus(HttpStatus.SERVICE_UNAVAILABLE.value());
        error.setDetail("The running SQL plan artifact could not be identified");
        return ResponseEntity
                .status(HttpStatus.SERVICE_UNAVAILABLE)
                .body(error);
    }

    @ExceptionHandler(Exception.class)
    public ResponseEntity<?> handleAllExceptions(Exception ex) {
        logger.error("Unhandled exception", ex);
        
        // 建议不要直接暴露 ex.getMessage 到生产，但开发阶段可以
        ProblemDetail error = new ProblemDetail();
        error.setType("ERROR");
        error.setTitle("Internal Server Error");
        error.setStatus(HttpStatus.INTERNAL_SERVER_ERROR.value());
        error.setDetail(ex.getMessage());
        return ResponseEntity
                .status(HttpStatus.INTERNAL_SERVER_ERROR)
                .body(error); // 自动转成 JSON
    }
}
