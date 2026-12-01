package edu.rihong.sqlplan.web;

import edu.rihong.sqlplan.service.SqlPlanService;
import edu.rihong.sqlplan.service.SqlPlanServiceIdentity;
import org.springframework.http.MediaType;
import org.springframework.web.bind.annotation.*;

import java.util.Map;

@RestController
@RequestMapping("/plan")
public class PlanController {

    private final SqlPlanService sqlPlanService;
    private final SqlPlanServiceIdentity serviceIdentity;

    public PlanController(
            SqlPlanService sqlPlanService,
            SqlPlanServiceIdentity serviceIdentity
    ) {
        this.sqlPlanService = sqlPlanService;
        this.serviceIdentity = serviceIdentity;
    }

    @GetMapping(value = "/metadata", produces = MediaType.APPLICATION_JSON_VALUE)
    public Map<String, Object> getServiceMetadata() {
        return serviceIdentity.requireMetadata();
    }

    // 返回 plain text 格式
    @PostMapping(value = "/text", consumes = MediaType.APPLICATION_JSON_VALUE, produces = MediaType.TEXT_PLAIN_VALUE)
    public String getLogicalPlanText(@RequestBody PlanRequest req) throws Exception {
        String dbPath = req.getDbPath();
        // The parser uses Lex.MYSQL, where backticks quote identifiers and
        // double quotes delimit string literals, so the SQL is passed as is.
        String sql = req.getSql();
        return sqlPlanService.getLogicalPlanText(dbPath, sql);
    }

    // 返回 XML 格式
    @PostMapping(value = "/xml", consumes = MediaType.APPLICATION_JSON_VALUE, produces = MediaType.TEXT_XML_VALUE)
    public String getLogicalPlanXml(@RequestBody PlanRequest req) throws Exception {
        String dbPath = req.getDbPath();
        // The parser uses Lex.MYSQL, where backticks quote identifiers and
        // double quotes delimit string literals, so the SQL is passed as is.
        String sql = req.getSql();
        return sqlPlanService.getLogicalPlanXml(dbPath, sql);
    }

    // 返回 json 格式
    @PostMapping(value = "/json", consumes = MediaType.APPLICATION_JSON_VALUE, produces = MediaType.APPLICATION_JSON_VALUE)
    public String getLogicalPlanJson(@RequestBody PlanRequest req) throws Exception {
        String dbPath = req.getDbPath();
        // The parser uses Lex.MYSQL, where backticks quote identifiers and
        // double quotes delimit string literals, so the SQL is passed as is.
        String sql = req.getSql();
        return sqlPlanService.getLogicalPlanJson(dbPath, sql);
    }
}
