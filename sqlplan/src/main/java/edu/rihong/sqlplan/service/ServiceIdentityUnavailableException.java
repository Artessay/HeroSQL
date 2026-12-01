package edu.rihong.sqlplan.service;

/** Raised when the running sqlplan artifact cannot be identified safely. */
public class ServiceIdentityUnavailableException extends RuntimeException {
    public ServiceIdentityUnavailableException() {
        super("SQL plan service identity is unavailable");
    }
}
