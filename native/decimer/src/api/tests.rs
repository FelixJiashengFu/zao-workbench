//! Real HTTP, restricted to a loopback listener. No live jobs or credentials.
use super::*;
use serde_json::json;
use tiny_http::{Header, Method, Request, Response, Server};

const ID: &str = "0123456789abcdef0123456789abcdef";

fn next(server: &Server, method: Method, path: &str) -> Request {
    let request = server
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .expect("missing request");
    assert_eq!(request.method(), &method);
    assert_eq!(request.url(), path);
    request
}

fn serve(handler: impl FnOnce(Server) + Send + 'static) -> (String, std::thread::JoinHandle<()>) {
    let server = Server::http("127.0.0.1:0").unwrap();
    let origin = format!("http://{}", server.server_addr());
    (origin, std::thread::spawn(move || handler(server)))
}

fn create(server: &Server) -> String {
    let mut post = next(server, Method::Post, "/api/jobs");
    let mut body = String::new();
    post.as_reader().read_to_string(&mut body).unwrap();
    assert!(body.contains("name=\"file\"; filename=\"structure.pdf\""));
    assert!(body.contains("%PDF-1.7"));
    let response = json!({"id": ID}).to_string();
    post.respond(Response::from_string(response).with_status_code(202))
        .unwrap();
    format!("/api/jobs/{ID}")
}

async fn submit(endpoint: &str, cancel: oneshot::Receiver<()>) -> Result<Review> {
    run(
        endpoint,
        b"%PDF-1.7".to_vec(),
        ("pdf", "application/pdf"),
        cancel,
    )
    .await
}

#[tokio::test(flavor = "current_thread")]
async fn review_sorts_converts_pages_and_only_fetches_own_png_crops() {
    let (origin, task) = serve(|server| {
        let url = create(&server);
        let response = json!({
            "id":ID, "status":"done", "pages":12, "pagesProcessed":10,
            "truncated":true, "structuresDropped":1, "warnings":[{"message":"Page limit"}],
            "results":[
                {"index":1, "pageIndex":8, "smiles":"C", "valid":true, "incomplete":true,
                 "confidence":0.6, "isStructure":false, "cropUrl":"http://untrusted.invalid/"},
                {"index":0, "pageIndex":0, "smiles":"CCO", "valid":true, "confidence":0.9,
                 "svg":"ignored", "crop":"ignored"}
            ]
        });
        next(&server, Method::Get, &url)
            .respond(Response::from_string(response.to_string()))
            .unwrap();
        let png = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR\0\0\0\x01\0\0\0\x01";
        next(&server, Method::Get, &format!("{url}/media/crop-0.png"))
            .respond(Response::from_data(png.as_slice()))
            .unwrap();
        next(&server, Method::Get, &format!("{url}/media/crop-1.png"))
            .respond(Response::from_string("<svg/>"))
            .unwrap();
        next(&server, Method::Delete, &url)
            .respond(Response::empty(204))
            .unwrap();
    });
    let (_tx, rx) = oneshot::channel();
    let review = submit(&origin, rx).await.unwrap();
    task.join().unwrap();
    let value = serde_json::to_value(review).unwrap();
    assert_eq!(value["type"], "done");
    assert_eq!(value["warnings"], json!(["Page limit"]));
    assert_eq!(value["structures_dropped"], 1);
    let rows = &value["results"];
    assert_eq!(rows[0]["page"], 1);
    assert_eq!(rows[0]["smiles"], "CCO");
    assert!(
        rows[0]["crop"]
            .as_str()
            .unwrap()
            .starts_with("data:image/png;base64,")
    );
    assert_eq!(rows[1]["page"], 9);
    assert_eq!(rows[1]["is_structure"], false);
    assert_eq!(rows[1]["incomplete"], true);
    assert!(rows[1]["crop"].is_null());
    assert!(!value.to_string().contains(ID));
    assert!(!value.to_string().contains("ignored"));
}

#[tokio::test(flavor = "current_thread")]
async fn disconnect_during_poll_deletes_the_job() {
    let (tx, rx) = oneshot::channel();
    let (origin, task) = serve(|server| {
        let url = create(&server);
        let get = next(&server, Method::Get, &url);
        tx.send(()).unwrap();
        next(&server, Method::Delete, &url)
            .respond(Response::empty(204))
            .unwrap();
        drop(get);
    });
    assert_eq!(submit(&origin, rx).await.err().unwrap(), "Cancelled.");
    task.join().unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn failed_or_mismatched_jobs_are_cleaned_up() {
    for (id, state) in [(ID, "failed"), ("another", "done")] {
        let (origin, task) = serve(move |server| {
            let url = create(&server);
            let job = json!({"id":id, "status":state, "pages":1, "pagesProcessed":1});
            next(&server, Method::Get, &url)
                .respond(Response::from_string(job.to_string()))
                .unwrap();
            next(&server, Method::Delete, &url)
                .respond(Response::empty(500))
                .unwrap();
        });
        let (_tx, rx) = oneshot::channel();
        let error = submit(&origin, rx).await.err().unwrap();
        task.join().unwrap();
        assert!(error.contains(CLEANUP));
        assert!(!error.contains(ID));
    }
}

#[tokio::test(flavor = "current_thread")]
async fn reject_redirects_rate_limits_and_malformed_identifiers() {
    for (code, expected) in [(307, "Redirect"), (429, "busy"), (202, INVALID)] {
        let (origin, task) = serve(move |server| {
            let reply = Response::from_string(r#"{"id":"../../private"}"#)
                .with_status_code(code)
                .with_header(Header::from_bytes("Location", "/private").unwrap());
            next(&server, Method::Post, "/api/jobs")
                .respond(reply)
                .unwrap();
        });
        let (_tx, rx) = oneshot::channel();
        let error = submit(&origin, rx).await.err().unwrap();
        task.join().unwrap();
        assert!(error.contains(expected));
    }
}

#[tokio::test(flavor = "current_thread")]
async fn accumulated_pixels_limit_previews_but_keep_every_prediction() {
    let (origin, task) = serve(|server| {
        let url = create(&server);
        let results: Vec<_> = (0..3)
            .map(|index| {
                json!({
                    "index":index, "pageIndex":0, "smiles":"CCO", "valid":true, "confidence":0.9
                })
            })
            .collect();
        let job =
            json!({"id":ID, "status":"done", "pages":1, "pagesProcessed":1,"results":results});
        next(&server, Method::Get, &url)
            .respond(Response::from_string(job.to_string()))
            .unwrap();
        let mut png = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR".to_vec();
        png.extend(4000u32.to_be_bytes());
        png.extend(3000u32.to_be_bytes());
        for i in 0..2 {
            next(&server, Method::Get, &format!("{url}/media/crop-{i}.png"))
                .respond(Response::from_data(png.clone()))
                .unwrap();
        }
        next(&server, Method::Delete, &url)
            .respond(Response::empty(204))
            .unwrap();
    });
    let (_tx, rx) = oneshot::channel();
    let rows = submit(&origin, rx).await.unwrap().results;
    task.join().unwrap();
    assert_eq!(rows.len(), 3);
    assert!(rows[0].crop.is_some() && rows[1].crop.is_some());
    assert!(rows[2].crop.is_none());
    assert_eq!(rows[2].smiles, "CCO");
}
