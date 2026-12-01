package edu.rihong.sqlplan.service;

/** A query-specific parse, validation, or relational conversion failure. */
public class LogicalPlanGenerationException extends Exception {
    public LogicalPlanGenerationException(String message, Throwable cause) {
        super(message, cause);
    }
}
