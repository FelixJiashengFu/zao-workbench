//! Exercise the compiled stdio server against an ephemeral loopback Workbench.
use serde_json::{Value, json};
use std::{
    io::{BufRead, BufReader, Write},
    process::{Child, Command, Stdio},
    sync::mpsc::{self, Receiver},
    thread,
    time::Duration,
};
use tiny_http::{Header, Method, Request, Response, Server};

const WAIT: Duration = Duration::from_secs(8);

struct Session {
    process: Child,
    replies: Receiver<String>,
}

impl Drop for Session {
    fn drop(&mut self) {
        let _ = self.process.kill();
        let _ = self.process.wait();
    }
}

impl Session {
    fn start(port: u16, jobs: bool) -> Self {
        let mut process = Command::new(env!("CARGO_BIN_EXE_zao-mcp"))
            .env("ZAO_MCP_PORT", port.to_string())
            .env("ZAO_MCP_ALLOW_JOBS", if jobs { "1" } else { "0" })
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let stdout = BufReader::new(process.stdout.take().unwrap());
        let (tx, replies) = mpsc::channel();
        thread::spawn(move || {
            for line in stdout.lines().map_while(Result::ok) {
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        Self { process, replies }
    }

    fn send(&mut self, request: Value) {
        writeln!(self.process.stdin.as_mut().unwrap(), "{request}").unwrap();
    }

    fn rpc(&mut self, method: &str, params: Value) -> Value {
        self.send(json!({"jsonrpc":"2.0", "id":1, "method":method, "params":params}));
        let reply: Value = serde_json::from_str(&self.replies.recv_timeout(WAIT).unwrap()).unwrap();
        assert_eq!(reply["id"], 1);
        reply
    }

    fn initialize(&mut self) -> Vec<Value> {
        let reply = self.rpc(
            "initialize",
            json!({
                "protocolVersion":"2025-11-25", "capabilities":{},
                "clientInfo":{"name":"zao-test","version":"1"}
            }),
        );
        assert_eq!(reply["result"]["serverInfo"]["name"], "zao-mcp");
        assert_eq!(reply["result"]["protocolVersion"], "2025-11-25");
        self.send(json!({"jsonrpc":"2.0","method":"notifications/initialized"}));
        self.rpc("tools/list", json!({}))["result"]["tools"]
            .as_array()
            .unwrap()
            .clone()
    }

    fn call(&mut self, name: &str, args: Value) -> Value {
        self.rpc("tools/call", json!({"name":name,"arguments":args}))
    }
}

fn serve(f: impl FnOnce(Server) + Send + 'static) -> (u16, thread::JoinHandle<()>) {
    let server = Server::http("127.0.0.1:0").unwrap();
    let port = server.server_addr().to_ip().unwrap().port();
    (port, thread::spawn(move || f(server)))
}

fn next(server: &Server, method: Method, url: &str) -> Request {
    let request = server
        .recv_timeout(WAIT)
        .unwrap()
        .expect("missing HTTP request");
    assert_eq!(request.method(), &method);
    assert_eq!(request.url(), url);
    request
}

fn exchange(server: &Server, url: &str, reply: Value) -> Value {
    let mut request = next(server, Method::Post, url);
    let body: Value = serde_json::from_reader(request.as_reader()).unwrap();
    request
        .respond(Response::from_string(reply.to_string()))
        .unwrap();
    body
}

#[test]
fn only_read_only_routes_are_visible_and_callable_by_default() {
    let server = Server::http("127.0.0.1:0").unwrap();
    let mut client = Session::start(server.server_addr().to_ip().unwrap().port(), false);
    let tools = client.initialize();
    assert_eq!(tools.len(), 8);
    assert!(
        tools
            .iter()
            .all(|t| t["annotations"]["readOnlyHint"] == true)
    );
    assert!(tools.iter().any(|t| t["name"] == "zao_analyze"
        && t["inputSchema"]["properties"]["smiles"]["type"] == "array"));
    for (name, args) in [
        ("zao_encode", json!({"smiles":["CC"]})),
        ("zao_search", json!({"library":"demo","query_index":0})),
        ("zao_job", json!({"job_id":"../system"})),
        ("zao_molecules", json!({"library":"..%2f.."})),
        (
            "zao_analyze",
            json!({"smiles":["CC"], "url":"https://example.invalid"}),
        ),
        ("zao_inspect", json!({"smiles":vec!["C";37]})),
        ("zao_preflight", json!({"smiles":["CC"],"y":[1,2]})),
        ("zao_conformers", json!({"smiles":"CC","count":9})),
    ] {
        let reply = client.call(name, args);
        assert!(
            reply["error"].is_object() || reply["result"]["isError"] == true,
            "{name}: {reply}"
        );
    }
    assert!(server.try_recv().unwrap().is_none());
}

#[test]
fn discovery_works_with_request_scoped_metadata() {
    let mut client = Session::start(8765, false);
    let reply = client.rpc(
        "server/discover",
        json!({"_meta":{
            "io.modelcontextprotocol/protocolVersion":"2026-07-28",
            "io.modelcontextprotocol/clientInfo":{"name":"zao-test","version":"1"},
            "io.modelcontextprotocol/clientCapabilities":{}
        }}),
    );
    assert!(
        reply["result"]["capabilities"]["tools"].is_object(),
        "{reply}"
    );
}

#[test]
fn analysis_is_compact_and_redirects_are_refused() {
    let (port, server) = serve(|server| {
        let health = next(&server, Method::Get, "/api/health");
        health
            .respond(Response::from_string(r#"{"status":"ok","pid":3}"#))
            .unwrap();
        let analysis = exchange(
            &server,
            "/api/studio/analyze",
            json!({
                "rows":[{"valid":true,"similarity":1.0,"svg":"discard"}]
            }),
        );
        assert_eq!(
            analysis["molecules"][0],
            json!({"name":"ethanol","smiles":"CCO"})
        );
        assert_eq!(analysis["draw"], false);
        assert_eq!(analysis["query"], "CCO");
        let list = next(&server, Method::Get, "/api/libraries");
        list.respond(
            Response::empty(307).with_header(Header::from_bytes("Location", "/private").unwrap()),
        )
        .unwrap();
        assert!(
            server
                .recv_timeout(Duration::from_millis(250))
                .unwrap()
                .is_none()
        );
    });
    let mut client = Session::start(port, false);
    client.initialize();
    assert_eq!(
        client.call("zao_health", json!({}))["result"]["structuredContent"]["jobs_enabled"],
        false
    );
    let reply = client.call(
        "zao_analyze",
        json!({"smiles":["CCO"],"names":["ethanol"],"query":"CCO"}),
    );
    assert_eq!(
        reply["result"]["structuredContent"]["rows"][0]["similarity"],
        1.0
    );
    assert!(!reply.to_string().contains("discard"));
    let reply = client.call("zao_libraries", json!({}));
    assert_eq!(reply["result"]["isError"], true);
    assert!(reply.to_string().contains("307"));
    server.join().unwrap();
}

#[test]
fn opt_in_submits_bounded_jobs_and_reads_a_summary() {
    let (port, server) = serve(|server| {
        let id = json!({"job_id":"abcde12345"});
        let encode = exchange(&server, "/api/encode", id.clone());
        assert_eq!(encode["save_prefix"], "zao_mcp");
        assert_eq!(encode["num_conformers"], 3);
        let search = exchange(&server, "/api/search", id);
        assert_eq!(search["query_index"], 0);
        assert_eq!(search["save_csv"], false);
        let job = next(&server, Method::Get, "/api/jobs/abcde12345");
        job.respond(Response::from_string(
            json!({
                "kind":"search","status":"done","job_id":"abcde12345","logs":["discard"],
                "result":{"hits":[{"name":"test","score":0.8,"svg":"discard"}]}
            })
            .to_string(),
        ))
        .unwrap();
    });
    let mut client = Session::start(port, true);
    assert_eq!(client.initialize().len(), 10);
    for (name, args) in [
        ("zao_encode", json!({"smiles":["CCO"],"num_conformers":3})),
        ("zao_search", json!({"library":"test","query_index":0})),
    ] {
        let reply = client.call(name, args);
        assert_eq!(reply["result"]["structuredContent"]["job_id"], "abcde12345");
    }
    let job = client.call("zao_job", json!({"job_id":"abcde12345"}));
    assert!(!job.to_string().contains("discard"));
    assert_eq!(
        job["result"]["structuredContent"]["result"]["hits"][0]["score"],
        0.8
    );
    server.join().unwrap();
}

#[test]
fn limit_returned_data_after_pagination_and_keep_large_payloads_out() {
    let (port, server) = serve(|server| {
        let request = next(&server, Method::Get, "/api/libraries");
        let libraries: Vec<_> = (0..1101)
            .map(|i| json!({"stem":format!("lib_{i}"),"usable":true,"reason":"x".repeat(100)}))
            .collect();
        let data = json!({"libraries":libraries,"outputs_dir":"private"});
        assert!(data.to_string().len() > 128 * 1024);
        request
            .respond(Response::from_string(data.to_string()))
            .unwrap();
        let request = next(
            &server,
            Method::Get,
            "/api/libraries/lib_1100/molecules?q=x%26y&offset=0&limit=1&include_smiles=true",
        );
        let body = json!({"molecules":[{"name":"x".repeat(130*1024)}]});
        request
            .respond(Response::from_string(body.to_string()))
            .unwrap();
    });
    let mut client = Session::start(port, false);
    client.initialize();
    let reply = client.call("zao_libraries", json!({"offset":1100}));
    let page = &reply["result"]["structuredContent"];
    assert_eq!(page["libraries"][0]["stem"], "lib_1100");
    assert_eq!(page["total"], 1101);
    assert_eq!(page["has_more"], false);
    assert!(!reply.to_string().contains("private"));
    let large = client.call(
        "zao_molecules",
        json!({"library":"lib_1100","q":"x&y","limit":1}),
    );
    assert_eq!(large["result"]["isError"], true);
    assert!(large.to_string().contains("too large"));
    server.join().unwrap();
}
